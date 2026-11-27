#pragma once

#include <memory>

#include "Debug/Validation.h"
#include "DescriptorHeapService.h"
#include "GraphServices.h"
#include "VkGraphResourceAllocator.h"
#include "VkMemoryAllocator.h"
#include "VkRenderDevice.h"

namespace muyo_llm
{
/// Owns the Muyo subsystems a windowless, compute-only consumer needs.
///
/// Modelled on the device/graph split Muyo made in #272/#277/#318, minus everything that assumes a
/// window or a renderer: no surface, no swapchain, no ImGui, no engine resource manager, no sampler or
/// descriptor-set manager (the graph's descriptors live in `m_descriptorHeap`). The order below is the
/// order `VkRenderDevice`'s tests use, and the destructor reverses it, because the allocator and the
/// heap allocate against the device and must be destroyed before it.
///
/// The device is still the process-wide singleton `GetRenderDevice()`. That is the remaining global in
/// this consumer, and Muyo #53 owns making the device layer injectable; this class is the smallest
/// thing that works until then.
///
/// Construction requires a GPU. It does not require a window.
class HeadlessContext
{
public:
    /// Initialise the device, its memory allocator, the graph resource allocator and the descriptor heap.
    HeadlessContext()
    {
        // Validation is the host's opt-in since Muyo #58/#277: linking `muyo_device` no longer appends
        // the layer or creates a messenger. `InitializeDeviceWithValidation` is `muyo_debug`'s helper
        // for exactly this, and keeps the previous behaviour where a validation error aborts the run.
        Muyo::InitializeDeviceWithValidation(Muyo::GetRenderDevice(), {});

        // The graph path is descriptor-heap-only since Muyo B1b. Requesting both extensions here makes
        // a device without them fail at creation naming the extension, rather than at the first graph
        // node once the heap service is asked to initialise. `CreateDevice` still verifies the
        // `descriptorHeap` and `shaderUntypedPointers` features before enabling them.
        Muyo::GetRenderDevice()->CreateDevice(
            {VK_EXT_DESCRIPTOR_HEAP_EXTENSION_NAME, VK_KHR_SHADER_UNTYPED_POINTERS_EXTENSION_NAME}, {}, nullptr, {});
        Muyo::GetRenderDevice()->CreateCommandPools();
        Muyo::GetMemoryAllocator()->Initalize(Muyo::GetRenderDevice());

        // The graph's resources come from this allocator (#272). It is device- and allocator-scoped, so
        // it must outlive every builder; `HeadlessContext` owns it and `GraphServices()` publishes it.
        m_resourceAllocator = Muyo::CreateVkGraphResourceAllocator(Muyo::GetRenderDevice());

        // The graph's descriptors now live in one process-wide heap the host injects. Initialise it
        // after the device and before any graph is built; it must outlive every builder.
        //
        // The defaults (256 static / 32 ring slots) are sized for a frame-sized graph, not for a
        // whole-model decode graph: qwen2.5-0.5B has 371 distinct static descriptors (291 weights,
        // 48 KV-cache buffers, 24 score masks, 8 I/O/dummy buffers) and about 820 per-execution
        // descriptor uses per token, so Build() exhausts the default and Execute() would exhaust the
        // ring. Size both with headroom for larger models; F19 records the upstream error/default
        // problem. inFlightCount matches the builder's default of one execution at a time.
        m_descriptorHeap.Initialize(Muyo::GetRenderDevice(), Muyo::DescriptorHeapService::Config{.imageSlots = 64,
                                                                                                 .bufferSlots = 2048,
                                                                                                 .accelerationSlots = 8,
                                                                                                 .samplerSlots = 16,
                                                                                                 .ringSlots = 2048,
                                                                                                 .inFlightCount = 1});
        GraphResourceAllocatorHandle() = m_resourceAllocator.get();
        DescriptorHeapServiceHandle() = &m_descriptorHeap;
    }

    /// Tear every subsystem down in the inverse of the construction order.
    ~HeadlessContext()
    {
        DescriptorHeapServiceHandle() = nullptr;
        GraphResourceAllocatorHandle() = nullptr;
        m_descriptorHeap.Shutdown();
        // Every builder that allocated through the allocator is already destroyed: a graph owns its
        // resources and the caller's builder scope is inside this context's.
        m_resourceAllocator.reset();
        Muyo::GetRenderDevice()->DestroyCommandPools();
        Muyo::GetMemoryAllocator()->Unintialize();
        Muyo::GetRenderDevice()->DestroyDevice();
        Muyo::GetRenderDevice()->Unintialize();
    }

    /// @return The heap every graph built under this context shares.
    Muyo::DescriptorHeapService& GetDescriptorHeap() { return m_descriptorHeap; }
    /// @return The allocator every graph built under this context allocates through.
    Muyo::RenderGraph::IGraphResourceAllocator& GetResourceAllocator() { return *m_resourceAllocator; }

    /// Owns process-wide subsystems; copying would tear them down twice.
    HeadlessContext(const HeadlessContext&) = delete;
    /// Owns process-wide subsystems; copying would tear them down twice.
    HeadlessContext& operator=(const HeadlessContext&) = delete;

private:
    Muyo::DescriptorHeapService m_descriptorHeap;
    std::unique_ptr<Muyo::RenderGraph::IGraphResourceAllocator> m_resourceAllocator;
};
}  // namespace muyo_llm
