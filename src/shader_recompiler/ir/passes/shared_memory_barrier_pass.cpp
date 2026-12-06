// SPDX-FileCopyrightText: Copyright 2024 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <unordered_map>
#include <unordered_set>
#include "common/logging/log.h"
#include "shader_recompiler/info.h"
#include "shader_recompiler/ir/breadth_first_search.h"
#include "shader_recompiler/ir/ir_emitter.h"
#include "shader_recompiler/ir/passes/resource_pass.h"
#include "shader_recompiler/ir/program.h"
#include "shader_recompiler/profile.h"

namespace Shader::Optimization {

static bool IsLoadShared(const IR::Inst& inst) {
    return inst.GetOpcode() == IR::Opcode::LoadSharedU16 ||
           inst.GetOpcode() == IR::Opcode::LoadSharedU32 ||
           inst.GetOpcode() == IR::Opcode::LoadSharedU64;
}

static bool IsWriteShared(const IR::Inst& inst) {
    const IR::Opcode opcode = inst.GetOpcode();
    if (opcode >= IR::Opcode::SharedAtomicIAdd32 && opcode <= IR::Opcode::SharedAtomicCmpSwap64) {
        return !inst.Flags<bool>();
    }
    return opcode == IR::Opcode::WriteSharedU16 || opcode == IR::Opcode::WriteSharedU32 ||
           opcode == IR::Opcode::WriteSharedU64;
}

// Inserts barriers when a shared memory write and read occur in the same basic block.
static void EmitBarrierInBlock(IR::Block* block) {
    enum class BarrierAction : u32 {
        None,
        BarrierOnWrite,
        BarrierOnRead,
    };
    BarrierAction action{};
    for (IR::Inst& inst : block->Instructions()) {
        if (IsLoadShared(inst)) {
            if (action == BarrierAction::BarrierOnRead) {
                IR::IREmitter ir{*block, IR::Block::InstructionList::s_iterator_to(inst)};
                ir.Barrier();
            }
            action = BarrierAction::BarrierOnWrite;
            continue;
        }
        if (IsWriteShared(inst)) {
            if (action == BarrierAction::BarrierOnWrite) {
                IR::IREmitter ir{*block, IR::Block::InstructionList::s_iterator_to(inst)};
                ir.Barrier();
            }
            action = BarrierAction::BarrierOnRead;
        }
    }
    if (action != BarrierAction::None) {
        IR::IREmitter ir{*block, --block->end()};
        ir.Barrier();
    }
}

using NodeSet = std::unordered_set<const IR::Block*>;

static void EmitBarrierAtBlockStart(IR::Block* block) {
    auto insert_point = std::ranges::find_if_not(block->Instructions(), IR::IsPhi);
    IR::IREmitter ir{*block, insert_point};
    ir.Barrier();
}

static bool IsDivergent(const IR::U1& cond) {
    return IR::BreadthFirstSearch(cond, [](IR::Inst* inst) -> std::optional<bool> {
               if (inst->GetOpcode() == IR::Opcode::GetAttributeU32 &&
                   inst->Arg(0).Attribute() == IR::Attribute::LocalInvocationId) {
                   return true;
               }
               return std::nullopt;
           }) == true;
}

// Inserts a barrier after divergent conditional blocks to avoid undefined
// behavior when some threads write and others read from shared memory.
static void EmitBarrierInMergeBlock(const IR::AbstractSyntaxNode::Data& data,
                                    NodeSet& divergence_end, u32& divergence_depth) {
    const IR::U1 cond = data.if_node.cond;
    if (IsDivergent(cond)) {
        if (divergence_depth == 0) {
            EmitBarrierAtBlockStart(data.if_node.merge);
        }
        ++divergence_depth;
        divergence_end.emplace(data.if_node.merge);
    }
}

// A barrier inside a loop is invalid when different invocations leave on different iterations.
// Mark such loops so their shared-memory synchronization can be deferred to the merge block.
static NodeSet FindDivergentLoops(const IR::AbstractSyntaxList& syntax_list) {
    NodeSet divergent_loops;
    for (const IR::AbstractSyntaxNode& node : syntax_list) {
        switch (node.type) {
        case IR::AbstractSyntaxNode::Type::Repeat:
            if (IsDivergent(node.data.repeat.cond)) {
                divergent_loops.emplace(node.data.repeat.merge);
            }
            break;
        case IR::AbstractSyntaxNode::Type::Break:
            if (IsDivergent(node.data.break_node.cond)) {
                divergent_loops.emplace(node.data.break_node.merge);
            }
            break;
        default:
            break;
        }
    }
    return divergent_loops;
}

static constexpr u32 GcnSubgroupSize = 64;

void SharedMemoryBarrierPass(IR::Program& program, const RuntimeInfo& runtime_info,
                             const Profile& profile) {
    if (program.info.hw_stage != HwStage::Compute) {
        return;
    }
    const auto& cs_info = runtime_info.hw.cs;
    const u32 shared_memory_size = cs_info.shared_memory_size;
    const u32 threadgroup_size =
        cs_info.workgroup_size[0] * cs_info.workgroup_size[1] * cs_info.workgroup_size[2];
    // The compiler can only omit barriers when the local workgroup size is the same as the HW
    // subgroup.
    if (shared_memory_size == 0 || threadgroup_size != GcnSubgroupSize ||
        !profile.needs_lds_barriers) {
        return;
    }
    using Type = IR::AbstractSyntaxNode::Type;
    u32 divergence_depth{};
    NodeSet divergence_end;
    const NodeSet divergent_loops = FindDivergentLoops(program.syntax_list);
    for (const IR::AbstractSyntaxNode& node : program.syntax_list) {
        if (node.type == Type::EndIf) {
            if (divergence_end.contains(node.data.end_if.merge)) {
                --divergence_depth;
            }
            continue;
        }
        // Check if branch depth is zero, we don't want to insert barrier in potentially divergent
        // code.
        if (node.type == Type::If) {
            EmitBarrierInMergeBlock(node.data, divergence_end, divergence_depth);
            continue;
        }
        if (node.type == Type::Loop && divergent_loops.contains(node.data.loop.merge)) {
            ++divergence_depth;
            continue;
        }
        if (node.type == Type::Repeat && divergent_loops.contains(node.data.repeat.merge)) {
            ASSERT(divergence_depth > 0);
            --divergence_depth;
            if (divergence_depth == 0) {
                EmitBarrierAtBlockStart(node.data.repeat.merge);
            }
            continue;
        }
        if (node.type == Type::Block && divergence_depth == 0) {
            EmitBarrierInBlock(node.data.block);
        }
    }
}

// A workgroup of up to 64 invocations is a single wavefront on GCN, executing in lockstep, so its
// invocations can hand data to each other through buffer memory with nothing in between: a store
// by one lane is seen by the loads the other lanes issue after it, and the compiler drops
// s_barrier for such workgroups. Hardware without 64 wide subgroups runs the workgroup as several
// subgroups that run independently, so a load can see what another lane stored before or after
// the store, depending on how the subgroups are scheduled. inFAMOUS Second Son merge sorts its
// particles like this, several merge passes in one dispatch, each reading what the other lanes
// wrote in the pass before, and the sorted lists came out with entries duplicated and others
// lost, which drew the same particle several times over and flickered from frame to frame.
// Workgroup barriers are placed between such stores and loads, where every invocation that is
// still running gets to them.

static bool IsBufferLoad(const IR::Inst& inst) {
    switch (inst.GetOpcode()) {
    case IR::Opcode::LoadBufferU8:
    case IR::Opcode::LoadBufferU16:
    case IR::Opcode::LoadBufferU32:
    case IR::Opcode::LoadBufferU32x2:
    case IR::Opcode::LoadBufferU32x3:
    case IR::Opcode::LoadBufferU32x4:
    case IR::Opcode::LoadBufferU64:
    case IR::Opcode::LoadBufferF32:
    case IR::Opcode::LoadBufferF32x2:
    case IR::Opcode::LoadBufferF32x3:
    case IR::Opcode::LoadBufferF32x4:
    case IR::Opcode::LoadBufferFormatF32:
        return true;
    default:
        return false;
    }
}

static bool IsBufferPlainStore(const IR::Inst& inst) {
    return IsBufferStore(inst) && !IsBufferAtomic(inst);
}

static std::optional<u32> BufferBinding(const IR::Inst& inst) {
    const IR::Value handle = inst.Arg(0);
    if (!handle.IsImmediate() || handle.Type() != IR::Type::U32) {
        return std::nullopt;
    }
    return handle.U32();
}

// The element an access addresses, with constant strides and offsets taken off, so that accesses
// to different members of the same element, like those of an invocation's own element, compare
// equal.
static IR::Value AddressRoot(IR::Value value) {
    for (u32 depth = 0; depth < 16 && !value.IsImmediate(); ++depth) {
        const IR::Inst* inst = value.Inst();
        switch (inst->GetOpcode()) {
        case IR::Opcode::IAdd32:
        case IR::Opcode::IMul32:
        case IR::Opcode::BitwiseOr32:
            if (inst->Arg(1).IsImmediate()) {
                value = inst->Arg(0);
                continue;
            }
            if (inst->Arg(0).IsImmediate()) {
                value = inst->Arg(1);
                continue;
            }
            return value;
        case IR::Opcode::ShiftLeftLogical32:
            if (inst->Arg(1).IsImmediate()) {
                value = inst->Arg(0);
                continue;
            }
            return value;
        default:
            return value;
        }
    }
    return value;
}

// Whether a value can differ between the invocations of a workgroup.
static bool IsVaryingValue(const IR::Value& value) {
    if (value.IsImmediate()) {
        return false;
    }
    return IR::BreadthFirstSearch(value.Inst(), [](const IR::Inst* inst) -> std::optional<bool> {
               switch (inst->GetOpcode()) {
               case IR::Opcode::GetAttributeU32:
                   if (inst->Arg(0).Attribute() == IR::Attribute::LocalInvocationId ||
                       inst->Arg(0).Attribute() == IR::Attribute::LocalInvocationIndex) {
                       return true;
                   }
                   break;
               case IR::Opcode::LaneId:
               case IR::Opcode::DataAppend:
               case IR::Opcode::DataConsume:
                   return true;
               default:
                   if (IsBufferAtomic(*inst)) {
                       return true;
                   }
                   break;
               }
               return std::nullopt;
           }) == true;
}

struct BufferAccessSite {
    const IR::Inst* inst;
    u32 binding;
    IR::Value root;
    bool is_store;
    size_t order;
    std::vector<size_t> loops;
};

// Buffers an invocation stores to and then loads another invocation's elements of, in program
// order or around a loop.
static std::unordered_set<u32> FindSharedBuffers(const IR::Program& program) {
    using Type = IR::AbstractSyntaxNode::Type;
    std::vector<BufferAccessSite> sites;
    std::vector<size_t> loops;
    size_t order{};
    for (size_t i = 0; i < program.syntax_list.size(); ++i) {
        const IR::AbstractSyntaxNode& node = program.syntax_list[i];
        if (node.type == Type::Loop) {
            loops.push_back(i);
            continue;
        }
        if (node.type == Type::Repeat) {
            if (!loops.empty()) {
                loops.pop_back();
            }
            continue;
        }
        if (node.type != Type::Block) {
            continue;
        }
        for (const IR::Inst& inst : node.data.block->Instructions()) {
            const bool is_store = IsBufferPlainStore(inst);
            if (!is_store && !IsBufferLoad(inst)) {
                continue;
            }
            const auto binding = BufferBinding(inst);
            if (!binding) {
                continue;
            }
            sites.push_back({&inst, *binding, AddressRoot(inst.Arg(1)), is_store, order++, loops});
        }
    }
    std::unordered_set<u32> stored;
    for (const auto& site : sites) {
        if (site.is_store) {
            stored.insert(site.binding);
        }
    }
    std::unordered_set<u32> shared;
    for (const auto& store : sites) {
        if (!store.is_store || shared.contains(store.binding)) {
            continue;
        }
        for (const auto& load : sites) {
            if (load.is_store || load.binding != store.binding || load.root == store.root) {
                continue;
            }
            const bool after = load.order > store.order;
            const bool around_loop = std::ranges::any_of(load.loops, [&](size_t loop) {
                return std::ranges::contains(store.loops, loop);
            });
            if (after || around_loop) {
                shared.insert(store.binding);
                break;
            }
        }
    }
    return shared;
}

static void EmitBufferBarrier(IR::IREmitter& ir) {
    // OpControlBarrier only orders workgroup memory here, the memory barriers around it order
    // the buffer accesses.
    ir.WorkgroupMemoryBarrier();
    ir.Barrier();
    ir.WorkgroupMemoryBarrier();
}

void Wave64BufferBarrierPass(IR::Program& program, const RuntimeInfo& runtime_info,
                             const Profile& profile) {
    if (program.info.hw_stage != HwStage::Compute || profile.subgroup_size == 0 ||
        profile.subgroup_size >= GcnSubgroupSize || !profile.needs_lds_barriers) {
        return;
    }
    const auto& cs_info = runtime_info.hw.cs;
    const u32 threadgroup_size =
        cs_info.workgroup_size[0] * cs_info.workgroup_size[1] * cs_info.workgroup_size[2];
    if (threadgroup_size <= profile.subgroup_size || threadgroup_size > GcnSubgroupSize) {
        return;
    }
    const std::unordered_set<u32> shared = FindSharedBuffers(program);
    if (shared.empty()) {
        return;
    }
    const auto is_shared_access = [&](const IR::Inst& inst, bool& is_store) {
        is_store = IsBufferPlainStore(inst);
        if (!is_store && !IsBufferLoad(inst)) {
            return false;
        }
        const auto binding = BufferBinding(inst);
        return binding && shared.contains(*binding);
    };
    const auto block_has_shared_access = [&](const IR::Block* block) {
        bool is_store{};
        return std::ranges::any_of(block->Instructions(), [&](const IR::Inst& inst) {
            return is_shared_access(inst, is_store);
        });
    };

    using Type = IR::AbstractSyntaxNode::Type;
    const auto& syntax_list = program.syntax_list;

    // An invocation that skips a branch with nothing but returning after it has left the
    // workgroup's barriers, so the invocations in the branch can still meet at them. Bounds
    // checks around a whole compute shader are like this.
    const auto is_exit_guard = [&](size_t if_index) {
        const IR::Block* merge = syntax_list[if_index].data.if_node.merge;
        size_t i = if_index + 1;
        for (u32 depth = 0; i < syntax_list.size(); ++i) {
            const auto& node = syntax_list[i];
            if (node.type == Type::If) {
                ++depth;
            } else if (node.type == Type::EndIf) {
                if (depth == 0 && node.data.end_if.merge == merge) {
                    break;
                }
                --depth;
            }
        }
        for (++i; i < syntax_list.size(); ++i) {
            const auto& node = syntax_list[i];
            if (node.type == Type::Return || node.type == Type::Unreachable) {
                continue;
            }
            if (node.type != Type::Block) {
                return false;
            }
            for (const IR::Inst& inst : node.data.block->Instructions()) {
                if (inst.MayHaveSideEffects() && inst.GetOpcode() != IR::Opcode::Epilogue &&
                    inst.GetOpcode() != IR::Opcode::ConditionRef) {
                    return false;
                }
            }
        }
        return true;
    };

    // Loops that invocations leave on different iterations can't hold a barrier.
    NodeSet varying_loops;
    for (const IR::AbstractSyntaxNode& node : syntax_list) {
        if (node.type == Type::Repeat && IsVaryingValue(node.data.repeat.cond)) {
            varying_loops.emplace(node.data.repeat.merge);
        } else if (node.type == Type::Break && IsVaryingValue(node.data.break_node.cond)) {
            varying_loops.emplace(node.data.break_node.merge);
        }
    }

    u32 num_barriers{};
    u32 divergence_depth{};
    bool divergent_access{};
    NodeSet divergence_end;
    for (size_t i = 0; i < syntax_list.size(); ++i) {
        const IR::AbstractSyntaxNode& node = syntax_list[i];
        switch (node.type) {
        case Type::If: {
            if (!IsVaryingValue(node.data.if_node.cond)) {
                break;
            }
            if (divergence_depth == 0 && is_exit_guard(i)) {
                break;
            }
            if (divergence_depth == 0) {
                divergent_access = false;
            }
            ++divergence_depth;
            divergence_end.emplace(node.data.if_node.merge);
            break;
        }
        case Type::EndIf:
            if (divergence_end.contains(node.data.end_if.merge)) {
                divergence_end.erase(node.data.end_if.merge);
                --divergence_depth;
                if (divergence_depth == 0 && divergent_access) {
                    // Every invocation that went through the branch has made its accesses.
                    IR::Block* merge = node.data.end_if.merge;
                    auto insert_point = std::ranges::find_if_not(merge->Instructions(), IR::IsPhi);
                    IR::IREmitter ir{*merge, insert_point};
                    EmitBufferBarrier(ir);
                    ++num_barriers;
                }
            }
            break;
        case Type::Loop:
            if (varying_loops.contains(node.data.loop.merge)) {
                if (divergence_depth == 0) {
                    divergent_access = false;
                }
                ++divergence_depth;
            }
            break;
        case Type::Repeat:
            if (varying_loops.contains(node.data.repeat.merge)) {
                --divergence_depth;
                if (divergence_depth == 0 && divergent_access) {
                    IR::Block* merge = node.data.repeat.merge;
                    auto insert_point = std::ranges::find_if_not(merge->Instructions(), IR::IsPhi);
                    IR::IREmitter ir{*merge, insert_point};
                    EmitBufferBarrier(ir);
                    ++num_barriers;
                }
            }
            break;
        case Type::Block: {
            IR::Block* block = node.data.block;
            if (divergence_depth != 0) {
                divergent_access |= block_has_shared_access(block);
                break;
            }
            enum class Pending { None, Load, Store };
            Pending pending{};
            for (auto it = block->Instructions().begin(); it != block->Instructions().end();
                 ++it) {
                bool is_store{};
                if (!is_shared_access(*it, is_store)) {
                    continue;
                }
                // Loads after stores, and stores after loads, of other invocations' elements.
                if ((is_store && pending == Pending::Load) ||
                    (!is_store && pending == Pending::Store)) {
                    IR::IREmitter ir{*block, it};
                    EmitBufferBarrier(ir);
                    ++num_barriers;
                }
                pending = is_store ? Pending::Store : Pending::Load;
            }
            if (pending != Pending::None) {
                IR::IREmitter ir{*block, block->end()};
                EmitBufferBarrier(ir);
                ++num_barriers;
            }
            break;
        }
        default:
            break;
        }
    }
    if (num_barriers != 0) {
        LOG_INFO(Render_Recompiler,
                 "Shader {:#018x}: {} workgroup barriers for invocations sharing {} buffers "
                 "within a wave64 workgroup",
                 program.info.pgm_hash, num_barriers, shared.size());
    }
}

} // namespace Shader::Optimization
