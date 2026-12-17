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
/// Muyo #324 removed the process-wide device and allocator; the host now constructs and owns both, and
/// passes them to the graph through `RenderGraphServices`. This class is that host: one device, one
/// memory allocator, one graph resource allocator and one descriptor heap, all owned here and destroyed
/// in reverse order. There is no GPU global left in this repository.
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
        Muyo::InitializeDeviceWithValidation(&m_device, {});

        // The graph path is descriptor-heap-only since Muyo B1b. Requesting both extensions here makes
        // a device without them fail at creation naming the extension, rather than at the first graph
        // node once the heap service is asked to initialise. `CreateDevice` still verifies the
        // `descriptorHeap` and `shaderUntypedPointers` features before enabling them.
        m_device.CreateDevice({VK_EXT_DESCRIPTOR_HEAP_EXTENSION_NAME, VK_KHR_SHADER_UNTYPED_POINTERS_EXTENSION_NAME},
                              {}, nullptr, {});
        m_device.CreateCommandPools();
        m_memoryAllocator.Initalize(&m_device);

        // The graph's resources come from this allocator (#272). It is device- and allocator-scoped, so
        // it must outlive every builder; this context owns it and `GraphServices()` publishes it.
        m_resourceAllocator = std::make_unique<Muyo::VkGraphResourceAllocator>(m_device, m_memoryAllocator);

        // The graph's descriptors live in one heap the host injects. Initialise it after the device and
        // before any graph is built; it must outlive every builder.
        //
        // The defaults (256 static / 32 ring slots) are sized for a frame-sized graph, not for a
        // whole-model decode graph: qwen2.5-0.5B has 371 distinct static descriptors (291 weights,
        // 48 KV-cache buffers, 24 score masks, 8 I/O/dummy buffers) and about 820 per-execution
        // descriptor uses per token, so Build() exhausts the default and Execute() would exhaust the
        // ring. Muyo now preflights and names the counts, but the host still decides the capacity;
        // F19 records the policy. inFlightCount matches the builder's default of one execution.
        m_descriptorHeap.Initialize(&m_device, Muyo::DescriptorHeapService::Config{.imageSlots = 64,
                                                                                   .bufferSlots = 2048,
                                                                                   .accelerationSlots = 8,
                                                                                   .samplerSlots = 16,
                                                                                   .ringSlots = 2048,
                                                                                   .inFlightCount = 1});
        RenderDeviceHandle() = &m_device;
        GraphResourceAllocatorHandle() = m_resourceAllocator.get();
        DescriptorHeapServiceHandle() = &m_descriptorHeap;
    }

    /// Tear every subsystem down in the inverse of the construction order.
    ~HeadlessContext()
    {
        DescriptorHeapServiceHandle() = nullptr;
        GraphResourceAllocatorHandle() = nullptr;
        RenderDeviceHandle() = nullptr;
        m_descriptorHeap.Shutdown();
        // Every builder that allocated through the allocator is already destroyed: a graph owns its
        // resources and the caller's builder scope is inside this context's.
        m_resourceAllocator.reset();
        m_device.DestroyCommandPools();
        m_memoryAllocator.Unintialize();
        m_device.DestroyDevice();
        m_device.Unintialize();
    }

    /// @return The device this context owns.
    Muyo::VkRenderDevice& GetDevice() { return m_device; }
    /// @return The memory allocator this context owns.
    Muyo::VkMemoryAllocator& GetMemoryAllocator() { return m_memoryAllocator; }
    /// @return The heap every graph built under this context shares.
    Muyo::DescriptorHeapService& GetDescriptorHeap() { return m_descriptorHeap; }
    /// @return The allocator every graph built under this context allocates through.
    Muyo::RenderGraph::IGraphResourceAllocator& GetResourceAllocator() { return *m_resourceAllocator; }

    /// Owns its subsystems; copying would tear them down twice.
    HeadlessContext(const HeadlessContext&) = delete;
    /// Owns its subsystems; copying would tear them down twice.
    HeadlessContext& operator=(const HeadlessContext&) = delete;

private:
    Muyo::VkRenderDevice m_device;
    Muyo::VkMemoryAllocator m_memoryAllocator;
    Muyo::DescriptorHeapService m_descriptorHeap;
    std::unique_ptr<Muyo::VkGraphResourceAllocator> m_resourceAllocator;
};
}  // namespace muyo_llm
