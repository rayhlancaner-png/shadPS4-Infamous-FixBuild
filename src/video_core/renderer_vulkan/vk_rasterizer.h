// SPDX-FileCopyrightText: Copyright 2024 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <vector>

#include "common/recursive_lock.h"
#include "common/shared_first_mutex.h"
#include "video_core/buffer_cache/buffer_cache.h"
#include "video_core/page_manager.h"
#include "video_core/renderer_vulkan/vk_pipeline_cache.h"
#include "video_core/renderer_vulkan/vk_scheduler.h"
#include "video_core/texture_cache/texture_cache.h"

namespace AmdGpu {
struct Liverpool;
}

namespace Core {
class MemoryManager;
}

namespace Vulkan {

class GraphicsPipeline;
class Runtime;

class Rasterizer {
public:
    explicit Rasterizer(const Instance& instance, Scheduler& scheduler, Runtime& runtime,
                        AmdGpu::Liverpool* liverpool);
    ~Rasterizer();

    [[nodiscard]] Scheduler& GetScheduler() noexcept {
        return scheduler;
    }

    [[nodiscard]] Runtime& GetRuntime() noexcept {
        return runtime;
    }

    [[nodiscard]] VideoCore::BufferCache& GetBufferCache() noexcept {
        return buffer_cache;
    }

    [[nodiscard]] VideoCore::TextureCache& GetTextureCache() noexcept {
        return texture_cache;
    }

    void Draw(bool is_indexed, u32 index_offset = 0);
    void DrawIndirect(bool is_indexed, VAddr arg_address, u32 offset, u32 size, u32 max_count,
                      VAddr count_address, u16 vertex_sgpr_offset, u16 instance_sgpr_offset);

    void DispatchDirect();
    void DispatchIndirect(VAddr address, u32 offset, u32 size);

    void ScopeMarker(fmt::string_view fmt, fmt::format_args args, auto&& func) {
        if (host_markers_enabled) {
            ScopeMarkerBegin(fmt::vformat(fmt, args));
            func();
            ScopeMarkerEnd();
        } else {
            func();
        }
    }

    void ScopeMarkerBegin(const std::string_view& str, bool from_guest = false);
    void ScopeMarkerEnd(bool from_guest = false);
    void ScopedMarkerInsert(const std::string_view& str, bool from_guest = false);
    void ScopedMarkerInsertColor(const std::string_view& str, const u32 color,
                                 bool from_guest = false);

    void FillBuffer(VAddr address, u32 num_bytes, u32 value, bool is_gds);
    void CopyBuffer(VAddr dst, VAddr src, u32 num_bytes, bool dst_gds, bool src_gds);
    u32 ReadDataFromGds(u32 gsd_offset);
    bool InvalidateMemory(VAddr addr, u64 size, bool assume_locks = false);
    /// Marks buffer memory a game thread is about to write as CPU modified ahead of it.
    void InvalidateBuffersAhead(VAddr addr, u64 size);
    bool ReadMemory(VAddr addr, u64 size, bool assume_locks = false);

    /// Reads a label the GPU waits on without copying back what the GPU wrote around it, if the
    /// GPU wrote none of its bytes. Returns false if it has to be read the usual way.
    bool ReadLabel(VAddr addr, u32& value);
    /// Notes memory written past its page protection, like fence values.
    void OnBackingWritten(VAddr addr, u64 size);
    bool IsMapped(VAddr addr, u64 size);
    void MapMemory(VAddr addr, u64 size);
    void RegisterMemory(VAddr addr, u64 size);
    void UnmapMemory(VAddr addr, u64 size);

    u64 Flush();
    void Finish();
    void OnSubmit();
    void OnFence();

    /// Handles a PIXEL_PIPE_STAT_DUMP event, the begin or the end of a query of the game: at the
    /// end the GPU writes the ZPASS sample counters of the given number of counter pairs for the
    /// samples drawn since the begin. Returns false if occlusion queries are not available, so the
    /// caller writes stand-ins.
    bool DumpOcclusionCounters(VAddr address, u32 num_counter_pairs);

    /// Stops counting samples for the ZPASS counters until the game's next draw, so passes of the
    /// emulator's own, like scaling the frame shown, aren't counted.
    void PauseOcclusionCounting() {
        EndOcclusionSegment();
    }

    /// Called for each frame the game flips. A file named trace_frame put in the user directory
    /// has the next whole frame traced: each of its draws and dispatches logged with what they
    /// draw to and read from.
    void OnGuestFlip(VAddr shown_address);

    PipelineCache& GetPipelineCache() {
        return pipeline_cache;
    }

    template <typename Func>
    void ForEachMappedRangeInRange(VAddr addr, u64 size, Func&& func) {
        const auto range = decltype(mapped_ranges)::interval_type::right_open(addr, addr + size);
        Common::RecursiveSharedLock lock{mapped_ranges_mutex};
        for (const auto& mapped_range : (mapped_ranges & range)) {
            func(mapped_range);
        }
    }

    std::thread::id GetGpuCommandProcessorThread();
#ifdef __linux__
    u32 GetGpuCommandProcessorThreadId();
#endif

private:
    void PrepareRenderState(const GraphicsPipeline* pipeline);
    RenderState BeginRendering(const GraphicsPipeline* pipeline);

    /// Returns where the guest places the samples of the draw's pixels, if the pipeline sets them.
    const vk::SampleLocationsInfoEXT* GuestSampleLocations(const GraphicsPipeline* pipeline);

    /// Sets what the draw writes to the PS4 Pro ID buffer, if it writes it.
    void SetIdBufferObject(const GraphicsPipeline* pipeline);
    void Resolve();
    void DepthStencilCopy(bool is_depth, bool is_stencil);
    void EliminateFastClear();

    void UpdateDynamicState(const GraphicsPipeline* pipeline, bool is_indexed) const;
    void UpdateViewportScissorState() const;
    void UpdateDepthStencilState() const;
    void UpdatePrimitiveState(bool is_indexed) const;
    void UpdateRasterizationState() const;
    void UpdateColorBlendingState(const GraphicsPipeline* pipeline) const;

    bool FilterDraw();

    void BindBuffers(const Shader::Info& stage, Shader::Backend::Bindings& binding,
                     Shader::PushData& push_data);
    void BindTextures(const Shader::Info& stage, Shader::Backend::Bindings& binding);
    bool BindResources(const Pipeline* pipeline);
    void BindComputePipeline(const ComputePipeline& pipeline);

    void BindVertexBuffers(const GraphicsPipeline* pipeline);
    void BindIndexBuffer(u32 index_offset = 0);

    void ResetBindings(bool is_compute);

    /// Returns true if a dispatch of one of the game's compute rings could run on the second
    /// queue, as far as the shader tells, before its resources are bound.
    bool CanBindOnAsync(const ComputePipeline& pipeline) const;

    /// Returns true if the dispatch bound can run on the second queue, making that wait for the
    /// graphics work submitted that writes what it reads or touches what it writes. False if
    /// binding it recorded graphics work, or graphics work not submitted yet is such.
    bool OrderOnAsync(u64 commands_before);

    /// Records the dispatch bound on the second queue.
    void DispatchOnAsync(const ComputePipeline& pipeline, u32 dim_x, u32 dim_y, u32 dim_z);

    bool IsComputeMetaClear(const Pipeline* pipeline);
    bool IsComputeImageCopy(const Pipeline* pipeline);
    bool IsComputeImageClear(const Pipeline* pipeline);

    /// Starts counting the samples of the draws recorded from now on in an occlusion query of its
    /// own, a segment, unless one is counting already. Ends the render pass to do so.
    void BeginOcclusionSegment();
    /// Ends the segment counting, if any. Ends the render pass to do so.
    void EndOcclusionSegment();
    /// Has the GPU write the counters of a query of the game whose begin counters are at the
    /// address, from the segments counted since.
    void WriteOcclusionCounters(VAddr address, u32 num_pairs, u64 first_segment);

    bool IsTracing() const {
        return trace_state == TraceState::Tracing;
    }
    /// Logs a command of the frame traced, with the render targets if it draws, and the textures
    /// bound for it since the last one.
    void TraceCommand(std::string_view kind, const Pipeline* pipeline, bool draws);

private:
    friend class VideoCore::BufferCache;

    const Instance& instance;
    Scheduler& scheduler;
    Runtime& runtime;
    VideoCore::PageManager page_manager;
    VideoCore::BufferCache buffer_cache;
    VideoCore::TextureCache texture_cache;
    AmdGpu::Liverpool* liverpool;
    Core::MemoryManager* memory;
    boost::icl::interval_set<VAddr> mapped_ranges;
    Common::SharedFirstMutex mapped_ranges_mutex;
    PipelineCache pipeline_cache;
    const bool host_markers_enabled;
    const bool guest_markers_enabled;

    /// A texture bound by a stage. Only the view and the type of the descriptor it was found with
    /// are needed to bind it, and copying all of it, nearly 400 bytes, was a good part of binding
    /// each texture. What it is made from is kept to find the image again if it was replaced.
    struct ImageBinding {
        VideoCore::ImageId image_id;
        VideoCore::ImageViewInfo view_info;
        VideoCore::TextureCache::BindingType type;
        AmdGpu::Image tsharp;
        const Shader::ImageResource* resource;
        u32 level;
    };
    std::array<ImageBinding, Shader::NUM_IMAGES> image_bindings;
    struct TargetBinding {
        VideoCore::ImageId image_id;
        VideoCore::TextureCache::ImageDesc desc;
    };
    std::array<TargetBinding, AmdGpu::NUM_COLOR_BUFFERS> cb_descs;
    std::pair<VideoCore::ImageId, VideoCore::TextureCache::ImageDesc> db_desc;

    boost::container::static_vector<vk::DescriptorImageInfo, Shader::NUM_IMAGES> image_infos;
    boost::container::static_vector<vk::DescriptorBufferInfo, Shader::NUM_BUFFERS> buffer_infos;

    struct BoundBuffer {
        const VideoCore::Buffer* buffer;
        u64 offset;
        u32 size;
        bool is_written;
    };
    /// Shader buffers, vertex buffers and the index buffer.
    boost::container::static_vector<BoundBuffer, Shader::NUM_BUFFERS + MaxVertexBufferCount + 1>
        bound_buffers;
    boost::container::static_vector<VideoCore::ImageId, Shader::NUM_IMAGES> bound_images;

    u32 set_write_index{};
    Pipeline::DescriptorWrites set_writes;
    Shader::PushData push_data;

    /// The vertex input last set in the command buffer, valid unless the dynamic state of the
    /// scheduler says it is dirty.
    VertexInputs<vk::VertexInputAttributeDescription2EXT> last_vertex_attributes;
    VertexInputs<vk::VertexInputBindingDescription2EXT> last_vertex_bindings;

    /// Everything the dynamic state of a draw is built from besides the registers covered by
    /// their version, as of the last draw that built it.
    struct DynamicStateInputs {
        u64 regs_version{};
        std::array<vk::ColorComponentFlags, AmdGpu::NUM_COLOR_BUFFERS> write_masks{};
        bool feedback_loop{};
        bool is_indexed{};

        bool operator==(const DynamicStateInputs&) const = default;
    };
    mutable DynamicStateInputs last_dynamic_inputs{};

    /// Everything the render targets of a draw are found from besides the registers covered by
    /// their version, as of the last draw that found them.
    struct RenderTargetInputs {
        u64 regs_version{};
        u64 image_generation{};
        std::array<u32, AmdGpu::NUM_COLOR_BUFFERS> cb_extents{};
        u32 db_extent{};
        u32 mrt_mask{};

        bool operator==(const RenderTargetInputs&) const = default;
    };
    RenderTargetInputs last_render_target_inputs{};

    bool attachment_feedback_loop{};
    /// The sample locations of the draw being recorded, if its pipeline sets them.
    const vk::SampleLocationsInfoEXT* sample_locations{};
    bool warned_sample_location_grid{};
    /// The object ID the last draw writing the ID buffer got. It counts the draws of a frame.
    u32 id_buffer_object{};
    bool needs_barrier{};
    /// Whether the draw being made reads memory in ways no accesses are kept for.
    bool untracked_access{};
    /// Whether the last work recorded was a dispatch, to count switches between draws and
    /// dispatches.
    bool last_work_compute{};
    /// The scheduler of the second queue the game's compute rings run on, if one is used, and
    /// the last of its ticks the graphics queue waits for.
    std::unique_ptr<Scheduler> async_scheduler;
    u64 async_tick_waited{};
    u64 graphics_tick_waited{};

    /// Occlusion queries for the game's ZPASS counters. A query of the game is a pair of dumps to
    /// its results, one to the begin counters of its counter pairs and one, 8 bytes on, to their
    /// end counters, and the game adds up end minus begin of each pair. Here the draws between the
    /// two are counted in segments, each an occlusion query that ends at a dump or at the end of a
    /// command buffer, and at the end dump the GPU writes the begin counters as 0 and the samples
    /// of each segment as the end counter of a pair of its own, in order with the game's commands.
    struct OpenOcclusionQuery {
        /// Where the begin counters were dumped to.
        VAddr address;
        /// The first segment counted for it.
        u64 first_segment;
    };
    static constexpr u32 NumOcclusionQueries = 4096;
    /// Queries begun and not ended kept at most, the oldest dropped for a new one.
    static constexpr size_t MaxOpenOcclusionQueries = 256;
    vk::UniqueQueryPool occlusion_pool;
    vk::QueryControlFlags occlusion_control{};
    /// Whether the game dumped counters yet.
    bool occlusion_used{};
    /// The segment counting, if any.
    bool occlusion_counting{};
    u32 occlusion_query{};
    u64 occlusion_segments_begun{};
    std::vector<OpenOcclusionQuery> open_occlusion_queries;
    struct {
        u64 begun;
        u64 ended;
        u64 dropped;
        u64 too_many_segments;
        u64 segments;
    } occlusion_stats{};

    enum class TraceState {
        Idle,
        Armed,
        Tracing,
    };
    TraceState trace_state{};
    /// Whether the draw having its textures bound reads a copy of an image it also draws to.
    bool copy_feedback_reads{};
    u32 trace_index{};
    u32 trace_poll{};
    std::string trace_textures;
};

} // namespace Vulkan
