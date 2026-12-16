#pragma once

#include "RenderGraph/RenderGraphBuilder.h"
#include "RenderGraph/RenderGraphResourceHandle.h"
#include "RenderGraph/RenderGraphResources.h"

namespace muyo_llm
{
/// Resolve a graph handle to the mutable buffer interface the host uploads to and reads back from.
///
/// `ResolveResource` returns a mutable `IGraphResource*` as of Muyo #341, so `IGraphBuffer::Map` and
/// `SetData` are called directly. This helper only performs the kind check and downcast; the graph
/// owns the allocation policy, the allocator owns the object, and the host only borrows it.
///
/// This replaces the engine `RenderResourceManager::GetResource<BufferResource>` lookup the consumer
/// used before the engine target was removed (#318). A null result means the handle names nothing the
/// graph can see, which is a declaration error in the caller rather than something to paper over.
/// @param builder Builder whose last `Build()` allocated or imported the resource.
/// @param handle  Resource handle the node and the declaration use.
/// @return The buffer, or nullptr when the handle is unknown or names another resource kind.
inline Muyo::RenderGraph::IGraphBuffer* ResolveBuffer(Muyo::RenderGraph::RenderGraphBuilder& builder,
                                                      const Muyo::RenderGraph::ResourceHandle& handle)
{
    Muyo::RenderGraph::IGraphResource* resource = builder.ResolveResource(handle);
    if (resource == nullptr || resource->GetResourceKind() != Muyo::RenderGraph::ResourceKind::BUFFER)
    {
        return nullptr;
    }
    return static_cast<Muyo::RenderGraph::IGraphBuffer*>(resource);
}
}  // namespace muyo_llm
