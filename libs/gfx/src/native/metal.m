#include "driver.h"
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <QuartzCore/CAMetalLayer.h>

static const unsigned char kernel_source[] = {
#embed "composite.metal"
};

/* Keep Objective-C ownership inside this translation unit. The opaque handles
 * crossing the C boundary each carry one retained reference. */
enum {
    METAL_BINDLESS_SAMPLED_CAP = 16384,
    METAL_BINDLESS_STORAGE_IMG_CAP = 4096,
    METAL_BINDLESS_SAMPLER_CAP = 256,
    METAL_BINDLESS_STORAGE_BUF_CAP = 4096,
    METAL_BINDLESS_SAMPLER_COUNT = 32,
    METAL_PUSH_STRIDE = 256,
};

/* Exact memory layout of `OpticsBindlessHeap` emitted by `slangc -target metal`
 * from `libs/gfx/src/shaders/optics_gfx_bindless.slang` (ADR-0212 / ADR-0243). */
typedef struct OpticsMetalBindlessHeap {
    MTLResourceID sampled[METAL_BINDLESS_SAMPLED_CAP];
    MTLResourceID storage[METAL_BINDLESS_STORAGE_IMG_CAP];
    MTLResourceID samplers[METAL_BINDLESS_SAMPLER_CAP];
    uint64_t storage_buffers[METAL_BINDLESS_STORAGE_BUF_CAP];
} OpticsMetalBindlessHeap;

_Static_assert(sizeof(MTLResourceID) == 8, "Metal 3/4 MTLResourceID must be 8 bytes");
_Static_assert(sizeof(OpticsMetalBindlessHeap) ==
                   (METAL_BINDLESS_SAMPLED_CAP + METAL_BINDLESS_STORAGE_IMG_CAP +
                    METAL_BINDLESS_SAMPLER_CAP + METAL_BINDLESS_STORAGE_BUF_CAP) *
                       8u,
               "OpticsMetalBindlessHeap layout must match optics_gfx_bindless.slang");

@interface OpticsMetalDevice : NSObject {
  @public
    id<MTLDevice> gpu;
    id<MTL4CommandQueue> queue;
    id<MTL4Compiler> compiler;
    id<MTLComputePipelineState> pipeline;
    optics_gfx_log_fn log;
    void *log_user;
    bool lost;

    /* Lazy Metal 4 bindless compute state (ADR-0243). */
    bool bindless_ready;
    bool residency_dirty;
    id<MTL4CommandAllocator> compute_alloc;
    id<MTL4CommandBuffer> compute_cmd;
    id<MTL4ArgumentTable> compute_args;
    id<MTLResidencySet> compute_residency;
    id<MTLResidencySet> copy_residency;
    id<MTLBuffer> bindless_heap;
    id<MTLBuffer> push_buf;
    NSMutableArray<id<MTLSamplerState>> *samplers;
    NSMutableDictionary<NSNumber *, id<MTLBuffer>> *storage_bufs;
}
@end
@implementation OpticsMetalDevice
@end

@interface OpticsMetalBindlessPipeline : NSObject {
  @public
    id<MTLComputePipelineState> pso;
    MTLSize threadgroup_size;
}
@end
@implementation OpticsMetalBindlessPipeline
@end

@interface OpticsMetalBindlessTexture : NSObject {
  @public
    OpticsMetalDevice *owner;
    id<MTLTexture> tex;
    uint32_t sampled_slot;
    uint32_t storage_slot;
    uint32_t width;
    uint32_t height;
    optics_gfx_format format;
    bool compute_writable;
}
@end
@implementation OpticsMetalBindlessTexture
@end

@interface OpticsMetalSurface : NSObject {
  @public
    OpticsMetalDevice *owner;
    CAMetalLayer *layer;
    id<CAMetalDrawable> drawable;
    id<MTL4CommandAllocator> allocator;
    id<MTL4CommandBuffer> commands;
    id<MTL4ArgumentTable> arguments;
    id<MTLResidencySet> residency;
    id<MTLBuffer> input, pixels;
    native_extent extent;
}
@end
@implementation OpticsMetalSurface
@end

optics_gfx_result native_open(const optics_gfx_device_desc *o, native_device **out) {
    @autoreleasepool {
        *out = nullptr;
        if (o->presentation && o->presentation != OPTICS_GFX_NATIVE_SURFACE_COCOA)
            return OPTICS_GFX_ERROR_UNSUPPORTED;
        if (o->validation == OPTICS_GFX_VALIDATION_ON &&
            ![NSProcessInfo.processInfo.environment[@"MTL_DEBUG_LAYER"] boolValue])
            return OPTICS_GFX_ERROR_UNSUPPORTED;
        OpticsMetalDevice *d = [OpticsMetalDevice new];
        d->gpu = MTLCreateSystemDefaultDevice();
        if (![d->gpu supportsFamily:MTLGPUFamilyMetal4])
            return OPTICS_GFX_ERROR_UNSUPPORTED;
        d->queue = [d->gpu newMTL4CommandQueue];
        d->log = o->log;
        d->log_user = o->log_user;
        NSError *error = nil;
        d->compiler = [d->gpu newCompilerWithDescriptor:[MTL4CompilerDescriptor new] error:&error];
        MTL4LibraryDescriptor *source = [MTL4LibraryDescriptor new];
        MTLCompileOptions *compileOptions = [MTLCompileOptions new];
        compileOptions.languageVersion = MTLLanguageVersion4_0;
        source.options = compileOptions;
        source.source = [[NSString alloc] initWithBytes:kernel_source
                                                 length:sizeof kernel_source
                                               encoding:NSUTF8StringEncoding];
        id<MTLLibrary> library =
            d->compiler ? [d->compiler newLibraryWithDescriptor:source error:&error] : nil;
        if (library) {
            MTL4LibraryFunctionDescriptor *fn = [MTL4LibraryFunctionDescriptor new];
            fn.library = library;
            fn.name = @"opticsComposite";
            MTL4ComputePipelineDescriptor *desc = [MTL4ComputePipelineDescriptor new];
            desc.computeFunctionDescriptor = fn;
            d->pipeline = [d->compiler newComputePipelineStateWithDescriptor:desc
                                                         compilerTaskOptions:nil
                                                                       error:&error];
        }
        if (!d->queue || !d->pipeline) {
            if (o->log && error)
                o->log(OPTICS_GFX_LOG_ERROR, "Metal", 0, "%s",
                       error.localizedDescription.UTF8String, o->log_user);
            return OPTICS_GFX_ERROR_BACKEND_FAILURE;
        }
        *out = (__bridge_retained native_device *)d;
        return OPTICS_GFX_OK;
    }
}
void native_close(native_device *d) {
    if (d)
        CFRelease((CFTypeRef)d);
}
optics_gfx_result native_resize(native_surface *surface, native_extent e) {
    OpticsMetalSurface *s = (__bridge OpticsMetalSurface *)surface;
    id<MTLBuffer> buffer = [s->owner->gpu newBufferWithLength:(NSUInteger)e.pitch * e.height
                                                      options:MTLResourceStorageModeShared];
    if (!buffer)
        return OPTICS_GFX_ERROR_OUT_OF_MEMORY;
    s->drawable = nil;
    s->pixels = buffer;
    s->extent = e;
    s->layer.drawableSize = CGSizeMake(e.width, e.height);
    return OPTICS_GFX_OK;
}
optics_gfx_result native_create(native_device *device, const native_surface_config *config,
                                native_surface **out) {
    const optics_gfx_surface_native_desc *w = config->window;
    native_extent e = config->extent;
    @autoreleasepool {
        if (w && (w->kind != OPTICS_GFX_NATIVE_SURFACE_COCOA || !w->handle_a))
            return OPTICS_GFX_ERROR_INVALID_ARGUMENT;
        OpticsMetalDevice *d = (__bridge OpticsMetalDevice *)device;
        OpticsMetalSurface *s = [OpticsMetalSurface new];
        s->owner = d;
        if (w) {
            s->layer = (__bridge CAMetalLayer *)w->handle_a;
            s->layer.device = d->gpu;
            s->layer.displaySyncEnabled = config->vsync;
            s->layer.pixelFormat = MTLPixelFormatBGRA8Unorm;
            s->layer.framebufferOnly = NO;
            s->layer.maximumDrawableCount = 2;
            s->layer.allowsNextDrawableTimeout = YES;
        }
        s->allocator = [d->gpu newCommandAllocator];
        s->commands = [d->gpu newCommandBuffer];
        MTL4ArgumentTableDescriptor *desc = [MTL4ArgumentTableDescriptor new];
        desc.maxBufferBindCount = 2;
        s->arguments = [d->gpu newArgumentTableWithDescriptor:desc error:nullptr];
        s->residency = [d->gpu newResidencySetWithDescriptor:[MTLResidencySetDescriptor new]
                                                       error:nullptr];
        if (!s->allocator || !s->commands || !s->arguments || !s->residency)
            return OPTICS_GFX_ERROR_BACKEND_FAILURE;
        optics_gfx_result r = native_resize((__bridge native_surface *)s, e);
        if (r == OPTICS_GFX_OK)
            *out = (__bridge_retained native_surface *)s;
        return r;
    }
}
void native_destroy(native_surface *s) {
    if (s)
        CFRelease((CFTypeRef)s);
}
optics_gfx_result native_submit(native_surface *surface, uint32_t *data, size_t bytes, bool read) {
    (void)read;
    @autoreleasepool {
        OpticsMetalSurface *s = (__bridge OpticsMetalSurface *)surface;
        OpticsMetalDevice *d = s->owner;
        if (d->lost)
            return OPTICS_GFX_ERROR_DEVICE_LOST;
        if (s->input.length < bytes)
            s->input = [d->gpu newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        if (!s->input)
            return OPTICS_GFX_ERROR_OUT_OF_MEMORY;
        memcpy(s->input.contents, data, bytes);
        native_extent e = s->extent;
        s->drawable = nil;
        if (s->layer) {
            s->drawable = [s->layer nextDrawable];
            if (!s->drawable)
                return OPTICS_GFX_ERROR_TIMEOUT;
            if (s->drawable.texture.width != e.width || s->drawable.texture.height != e.height) {
                s->drawable = nil;
                return OPTICS_GFX_ERROR_SURFACE_LOST;
            }
        }
        [s->allocator reset];
        [s->residency removeAllAllocations];
        [s->residency addAllocation:s->input];
        [s->residency addAllocation:s->pixels];
        [s->residency commit];
        [s->arguments setAddress:s->input.gpuAddress atIndex:0];
        [s->arguments setAddress:s->pixels.gpuAddress atIndex:1];
        id<MTL4CommandBuffer> command = s->commands;
        [command beginCommandBufferWithAllocator:s->allocator];
        [command useResidencySet:s->residency];
        if (s->layer)
            [command useResidencySet:s->layer.residencySet];
        id<MTL4ComputeCommandEncoder> encoder = [command computeCommandEncoder];
        if (!encoder) {
            [command endCommandBuffer];
            return OPTICS_GFX_ERROR_BACKEND_FAILURE;
        }
        [encoder setComputePipelineState:d->pipeline];
        [encoder setArgumentTable:s->arguments];
        [encoder dispatchThreads:MTLSizeMake(e.width, e.height, 1)
            threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
        if (s->drawable) {
            [encoder barrierAfterEncoderStages:MTLStageDispatch
                           beforeEncoderStages:MTLStageBlit
                             visibilityOptions:MTL4VisibilityOptionDevice];
            [encoder copyFromBuffer:s->pixels
                       sourceOffset:0
                  sourceBytesPerRow:e.pitch
                sourceBytesPerImage:e.pitch * e.height
                         sourceSize:MTLSizeMake(e.width, e.height, 1)
                          toTexture:s->drawable.texture
                   destinationSlice:0
                   destinationLevel:0
                  destinationOrigin:MTLOriginMake(0, 0, 0)];
        }
        [encoder endEncoding];
        [command endCommandBuffer];
        dispatch_semaphore_t done = dispatch_semaphore_create(0);
        __block bool success = false;
        MTL4CommitOptions *options = [MTL4CommitOptions new];
        [options addFeedbackHandler:^(id<MTL4CommitFeedback> feedback) {
          success = feedback.error == nil;
          dispatch_semaphore_signal(done);
        }];
        if (s->drawable)
            [d->queue waitForDrawable:s->drawable];
        [d->queue commit:&command count:1 options:options];
        if (s->drawable)
            [d->queue signalDrawable:s->drawable];
        if (dispatch_semaphore_wait(done, dispatch_time(DISPATCH_TIME_NOW, 10 * NSEC_PER_SEC)) ||
            !success) {
            d->lost = true;
            return OPTICS_GFX_ERROR_DEVICE_LOST;
        }
        return OPTICS_GFX_OK;
    }
}
optics_gfx_result native_present(native_surface *surface) {
    OpticsMetalSurface *s = (__bridge OpticsMetalSurface *)surface;
    if (!s->drawable)
        return OPTICS_GFX_ERROR_INVALID_STATE;
    [s->drawable present];
    s->drawable = nil;
    return OPTICS_GFX_OK;
}
optics_gfx_result native_read(native_surface *surface, optics_gfx_readback_region r, void *out) {
    OpticsMetalSurface *s = (__bridge OpticsMetalSurface *)surface;
    native_unpack(s->pixels.contents, s->extent, r, out);
    return OPTICS_GFX_OK;
}

optics_gfx_result native_prepare_readback(native_surface *surface) {
    (void)surface;
    /* The persistent output is already in shared storage. */
    return OPTICS_GFX_OK;
}
optics_gfx_result native_allocate(native_device *device, const optics_gfx_buffer_desc *o,
                                  native_buffer *out) {
    OpticsMetalDevice *d = (__bridge OpticsMetalDevice *)device;
    bool host = o->location == OPTICS_GFX_BUFFER_HOST_VISIBLE ||
                o->location == OPTICS_GFX_BUFFER_HOST_CACHED;
    id<MTLBuffer> b = o->initial_data
                          ? [d->gpu newBufferWithBytes:o->initial_data
                                                length:o->size
                                               options:MTLResourceStorageModeShared]
                          : [d->gpu newBufferWithLength:o->size
                                                options:host ? MTLResourceStorageModeShared
                                                             : MTLResourceStorageModePrivate];
    if (!b)
        return OPTICS_GFX_ERROR_OUT_OF_MEMORY;
    out->resource = (__bridge_retained void *)b;
    out->address = b.gpuAddress;
    if (host)
        out->mapped = b.contents;
    return OPTICS_GFX_OK;
}
void native_free(native_buffer *b) {
    CFRelease((CFTypeRef)b->resource);
}

/* ================================================================== */
/*  Metal 4 Bindless Compute backend (ADR-0243)                       */
/* ================================================================== */

static MTLSamplerAddressMode metal_address_mode(uint32_t mode) {
    switch (mode) {
    case OPTICS_GFX_ADDRESS_REPEAT:
        return MTLSamplerAddressModeRepeat;
    case OPTICS_GFX_ADDRESS_MIRRORED_REPEAT:
        return MTLSamplerAddressModeMirrorRepeat;
    case OPTICS_GFX_ADDRESS_CLAMP_TO_BORDER:
        return MTLSamplerAddressModeClampToBorderColor;
    default:
        return MTLSamplerAddressModeClampToEdge;
    }
}

static MTLPixelFormat metal_pixel_format(optics_gfx_format fmt) {
    switch (fmt) {
    case OPTICS_GFX_FORMAT_R8_UNORM:
        return MTLPixelFormatR8Unorm;
    case OPTICS_GFX_FORMAT_RGBA8_UNORM:
        return MTLPixelFormatRGBA8Unorm;
    case OPTICS_GFX_FORMAT_BGRA8_UNORM:
        return MTLPixelFormatBGRA8Unorm;
    case OPTICS_GFX_FORMAT_RGBA8_SRGB:
        return MTLPixelFormatRGBA8Unorm_sRGB;
    case OPTICS_GFX_FORMAT_BGRA8_SRGB:
        return MTLPixelFormatBGRA8Unorm_sRGB;
    case OPTICS_GFX_FORMAT_RGBA16_SFLOAT:
        return MTLPixelFormatRGBA16Float;
    case OPTICS_GFX_FORMAT_RGBA32_SFLOAT:
        return MTLPixelFormatRGBA32Float;
    default:
        return MTLPixelFormatInvalid;
    }
}

static optics_gfx_result ensure_metal_bindless(OpticsMetalDevice *d) {
    if (d->lost)
        return OPTICS_GFX_ERROR_DEVICE_LOST;
    if (d->bindless_ready)
        return OPTICS_GFX_OK;

    d->compute_alloc = [d->gpu newCommandAllocator];
    d->compute_cmd = [d->gpu newCommandBuffer];
    MTL4ArgumentTableDescriptor *atd = [MTL4ArgumentTableDescriptor new];
    atd.maxBufferBindCount = 2;
    d->compute_args = [d->gpu newArgumentTableWithDescriptor:atd error:nullptr];
    d->compute_residency = [d->gpu newResidencySetWithDescriptor:[MTLResidencySetDescriptor new]
                                                           error:nullptr];
    d->copy_residency = [d->gpu newResidencySetWithDescriptor:[MTLResidencySetDescriptor new]
                                                        error:nullptr];
    d->bindless_heap = [d->gpu newBufferWithLength:sizeof(OpticsMetalBindlessHeap)
                                           options:MTLResourceStorageModeShared];
    d->push_buf = [d->gpu newBufferWithLength:METAL_PUSH_STRIDE * 16u
                                      options:MTLResourceStorageModeShared];
    d->samplers = [NSMutableArray arrayWithCapacity:METAL_BINDLESS_SAMPLER_COUNT];
    d->storage_bufs = [NSMutableDictionary dictionary];
    if (!d->compute_alloc || !d->compute_cmd || !d->compute_args || !d->compute_residency ||
        !d->copy_residency || !d->bindless_heap || !d->push_buf)
        return OPTICS_GFX_ERROR_OUT_OF_MEMORY;

    memset(d->bindless_heap.contents, 0, sizeof(OpticsMetalBindlessHeap));
    OpticsMetalBindlessHeap *heap = (OpticsMetalBindlessHeap *)d->bindless_heap.contents;
    for (uint32_t slot = 0; slot < METAL_BINDLESS_SAMPLER_COUNT; ++slot) {
        const bool linear = (slot & 1u) != 0;
        const uint32_t u = (slot >> 1) & 3u;
        const uint32_t v = (slot >> 3) & 3u;
        MTLSamplerDescriptor *sd = [MTLSamplerDescriptor new];
        sd.minFilter = linear ? MTLSamplerMinMagFilterLinear : MTLSamplerMinMagFilterNearest;
        sd.magFilter = sd.minFilter;
        sd.mipFilter = MTLSamplerMipFilterNotMipmapped;
        sd.sAddressMode = metal_address_mode(u);
        sd.tAddressMode = metal_address_mode(v);
        sd.rAddressMode = MTLSamplerAddressModeClampToEdge;
        sd.borderColor = MTLSamplerBorderColorTransparentBlack;
        sd.normalizedCoordinates = YES;
        sd.supportArgumentBuffers = YES;
        id<MTLSamplerState> samp = [d->gpu newSamplerStateWithDescriptor:sd];
        if (!samp)
            return OPTICS_GFX_ERROR_BACKEND_FAILURE;
        [d->samplers addObject:samp];
        heap->samplers[slot] = samp.gpuResourceID;
    }

    [d->compute_residency addAllocation:d->bindless_heap];
    [d->compute_residency addAllocation:d->push_buf];
    [d->compute_residency commit];
    d->residency_dirty = false;
    d->bindless_ready = true;
    return OPTICS_GFX_OK;
}

static optics_gfx_result metal_commit_sync(OpticsMetalDevice *d, id<MTL4CommandBuffer> cmd) {
    dispatch_semaphore_t done = dispatch_semaphore_create(0);
    __block bool success = false;
    MTL4CommitOptions *options = [MTL4CommitOptions new];
    [options addFeedbackHandler:^(id<MTL4CommitFeedback> feedback) {
      success = feedback.error == nil;
      dispatch_semaphore_signal(done);
    }];
    [d->queue commit:&cmd count:1 options:options];
    if (dispatch_semaphore_wait(done, dispatch_time(DISPATCH_TIME_NOW, 10 * NSEC_PER_SEC)) ||
        !success) {
        d->lost = true;
        return OPTICS_GFX_ERROR_DEVICE_LOST;
    }
    return OPTICS_GFX_OK;
}

bool native_bindless_supported(native_device *device, optics_gfx_compute_bytecode_format format) {
    if (!device || format != OPTICS_GFX_COMPUTE_BYTECODE_MSL)
        return false;
    OpticsMetalDevice *d = (__bridge OpticsMetalDevice *)device;
    return !d->lost;
}

optics_gfx_result native_bindless_pipeline_create(native_device *device, const uint8_t *code,
                                                  size_t code_bytes, const char *entry_point,
                                                  const uint32_t workgroup_size[3],
                                                  native_bindless_pipeline **out) {
    @autoreleasepool {
        *out = nullptr;
        OpticsMetalDevice *d = (__bridge OpticsMetalDevice *)device;
        optics_gfx_result r = ensure_metal_bindless(d);
        if (r != OPTICS_GFX_OK)
            return r;

        NSString *src = [[NSString alloc] initWithBytes:code
                                                 length:code_bytes
                                               encoding:NSUTF8StringEncoding];
        if (!src)
            return OPTICS_GFX_ERROR_INVALID_ARGUMENT;

        NSError *error = nil;
        MTL4LibraryDescriptor *lib_desc = [MTL4LibraryDescriptor new];
        MTLCompileOptions *opts = [MTLCompileOptions new];
        opts.languageVersion = MTLLanguageVersion4_0;
        lib_desc.options = opts;
        lib_desc.source = src;
        id<MTLLibrary> library = [d->compiler newLibraryWithDescriptor:lib_desc error:&error];
        if (!library) {
            if (d->log && error)
                d->log(OPTICS_GFX_LOG_ERROR, "Metal", 0, "%s",
                       error.localizedDescription.UTF8String, d->log_user);
            return OPTICS_GFX_ERROR_BACKEND_FAILURE;
        }

        NSString *fn_name = nil;
        NSArray<NSString *> *names = library.functionNames;
        if (entry_point && entry_point[0] != '\0') {
            NSString *req = [NSString stringWithUTF8String:entry_point];
            if ([names containsObject:req])
                fn_name = req;
        }
        /* Slang renames MSL entry point `main` to `main_0` (E40100). */
        if (!fn_name && (!entry_point || strcmp(entry_point, "main") == 0)) {
            if ([names containsObject:@"main_0"])
                fn_name = @"main_0";
            else if ([names containsObject:@"main"])
                fn_name = @"main";
        }
        if (!fn_name && names.count > 0)
            fn_name = names.firstObject;
        if (!fn_name)
            return OPTICS_GFX_ERROR_INVALID_ARGUMENT;

        MTL4LibraryFunctionDescriptor *fn_desc = [MTL4LibraryFunctionDescriptor new];
        fn_desc.library = library;
        fn_desc.name = fn_name;
        MTL4ComputePipelineDescriptor *pipe_desc = [MTL4ComputePipelineDescriptor new];
        pipe_desc.computeFunctionDescriptor = fn_desc;
        id<MTLComputePipelineState> pso =
            [d->compiler newComputePipelineStateWithDescriptor:pipe_desc
                                           compilerTaskOptions:nil
                                                         error:&error];
        if (!pso) {
            if (d->log && error)
                d->log(OPTICS_GFX_LOG_ERROR, "Metal", 0, "%s",
                       error.localizedDescription.UTF8String, d->log_user);
            return OPTICS_GFX_ERROR_BACKEND_FAILURE;
        }

        const NSUInteger total_threads =
            (NSUInteger)workgroup_size[0] * workgroup_size[1] * workgroup_size[2];
        if (total_threads == 0 || total_threads > pso.maxTotalThreadsPerThreadgroup)
            return OPTICS_GFX_ERROR_OUT_OF_RANGE;

        OpticsMetalBindlessPipeline *p = [OpticsMetalBindlessPipeline new];
        p->pso = pso;
        p->threadgroup_size = MTLSizeMake(workgroup_size[0], workgroup_size[1], workgroup_size[2]);
        *out = (__bridge_retained native_bindless_pipeline *)p;
        return OPTICS_GFX_OK;
    }
}

void native_bindless_pipeline_destroy(native_bindless_pipeline *p) {
    if (p)
        CFRelease((CFTypeRef)p);
}

optics_gfx_result native_bindless_buffer_register(native_device *device, void *resource,
                                                  size_t size, optics_gfx_buffer_location location,
                                                  uint64_t offset, uint64_t range, uint32_t slot,
                                                  void **out_mirror) {
    (void)size;
    (void)range;
    @autoreleasepool {
        *out_mirror = nullptr;
        if (slot == 0 || slot >= METAL_BINDLESS_STORAGE_BUF_CAP)
            return OPTICS_GFX_ERROR_OUT_OF_RANGE;
        if (location == OPTICS_GFX_BUFFER_HOST_CACHED)
            return OPTICS_GFX_ERROR_UNSUPPORTED;
        OpticsMetalDevice *d = (__bridge OpticsMetalDevice *)device;
        optics_gfx_result r = ensure_metal_bindless(d);
        if (r != OPTICS_GFX_OK)
            return r;

        id<MTLBuffer> buf = (__bridge id<MTLBuffer>)resource;
        NSNumber *key = @(slot);
        id<MTLBuffer> prev = d->storage_bufs[key];
        if (prev && prev != buf)
            [d->compute_residency removeAllocation:prev];
        d->storage_bufs[key] = buf;
        [d->compute_residency addAllocation:buf];
        d->residency_dirty = true;

        OpticsMetalBindlessHeap *heap = (OpticsMetalBindlessHeap *)d->bindless_heap.contents;
        heap->storage_buffers[slot] = buf.gpuAddress + offset;
        return OPTICS_GFX_OK;
    }
}

void native_bindless_buffer_unregister(native_device *device, uint32_t slot) {
    @autoreleasepool {
        if (!device || slot == 0 || slot >= METAL_BINDLESS_STORAGE_BUF_CAP)
            return;
        OpticsMetalDevice *d = (__bridge OpticsMetalDevice *)device;
        if (!d->bindless_ready)
            return;
        OpticsMetalBindlessHeap *heap = (OpticsMetalBindlessHeap *)d->bindless_heap.contents;
        heap->storage_buffers[slot] = 0;
        NSNumber *key = @(slot);
        id<MTLBuffer> prev = d->storage_bufs[key];
        if (prev) {
            [d->compute_residency removeAllocation:prev];
            [d->storage_bufs removeObjectForKey:key];
            d->residency_dirty = true;
        }
    }
}

void native_bindless_buffer_free_mirror(void *mirror) {
    (void)mirror;
}

optics_gfx_result native_bindless_buffer_copy_sync(native_device *device, void *dst_res,
                                                   void *src_res, size_t bytes) {
    @autoreleasepool {
        OpticsMetalDevice *d = (__bridge OpticsMetalDevice *)device;
        optics_gfx_result r = ensure_metal_bindless(d);
        if (r != OPTICS_GFX_OK)
            return r;

        id<MTLBuffer> src = (__bridge id<MTLBuffer>)src_res;
        id<MTLBuffer> dst = (__bridge id<MTLBuffer>)dst_res;
        [d->copy_residency removeAllAllocations];
        [d->copy_residency addAllocation:src];
        [d->copy_residency addAllocation:dst];
        [d->copy_residency commit];

        [d->compute_alloc reset];
        id<MTL4CommandBuffer> cmd = d->compute_cmd;
        [cmd beginCommandBufferWithAllocator:d->compute_alloc];
        [cmd useResidencySet:d->copy_residency];
        id<MTL4ComputeCommandEncoder> encoder = [cmd computeCommandEncoder];
        if (!encoder) {
            [cmd endCommandBuffer];
            return OPTICS_GFX_ERROR_BACKEND_FAILURE;
        }
        [encoder copyFromBuffer:src sourceOffset:0 toBuffer:dst destinationOffset:0 size:bytes];
        [encoder endEncoding];
        [cmd endCommandBuffer];
        return metal_commit_sync(d, cmd);
    }
}

void native_bindless_texture_destroy(native_texture *tex) {
    @autoreleasepool {
        if (!tex || !tex->resource)
            return;
        OpticsMetalBindlessTexture *mt = (__bridge OpticsMetalBindlessTexture *)tex->resource;
        OpticsMetalDevice *d = mt->owner;
        if (d && d->bindless_ready) {
            OpticsMetalBindlessHeap *heap = (OpticsMetalBindlessHeap *)d->bindless_heap.contents;
            if (mt->sampled_slot < METAL_BINDLESS_SAMPLED_CAP)
                heap->sampled[mt->sampled_slot] = (MTLResourceID){0};
            if (mt->compute_writable && mt->storage_slot < METAL_BINDLESS_STORAGE_IMG_CAP)
                heap->storage[mt->storage_slot] = (MTLResourceID){0};
            if (mt->tex) {
                [d->compute_residency removeAllocation:mt->tex];
                d->residency_dirty = true;
            }
        }
        CFRelease((CFTypeRef)tex->resource);
        tex->resource = nullptr;
    }
}

optics_gfx_result native_bindless_image_readback(native_device *device, const native_texture *tex,
                                                 uint32_t width, uint32_t height, uint32_t bpp,
                                                 optics_gfx_format format, void *out_pixels) {
    (void)format;
    @autoreleasepool {
        if (!device || !tex || !tex->resource || !out_pixels)
            return OPTICS_GFX_ERROR_INVALID_ARGUMENT;
        OpticsMetalDevice *d = (__bridge OpticsMetalDevice *)device;
        if (d->lost)
            return OPTICS_GFX_ERROR_DEVICE_LOST;
        OpticsMetalBindlessTexture *mt = (__bridge OpticsMetalBindlessTexture *)tex->resource;
        [mt->tex getBytes:out_pixels
              bytesPerRow:(NSUInteger)width * bpp
               fromRegion:MTLRegionMake2D(0, 0, width, height)
              mipmapLevel:0];
        return OPTICS_GFX_OK;
    }
}

optics_gfx_result
native_bindless_submit(native_device *device, const native_bindless_image_desc *images,
                       size_t image_count, const native_bindless_upload_buf *uploads,
                       size_t upload_count, const native_bindless_dispatch *dispatches,
                       size_t dispatch_count) {
    (void)uploads;
    (void)upload_count;
    @autoreleasepool {
        OpticsMetalDevice *d = (__bridge OpticsMetalDevice *)device;
        optics_gfx_result r = ensure_metal_bindless(d);
        if (r != OPTICS_GFX_OK)
            return r;

        OpticsMetalBindlessHeap *heap = (OpticsMetalBindlessHeap *)d->bindless_heap.contents;
        for (size_t i = 0; i < image_count; ++i) {
            const native_bindless_image_desc *img = &images[i];
            if (img->sampled_slot == 0 || img->sampled_slot >= METAL_BINDLESS_SAMPLED_CAP)
                return OPTICS_GFX_ERROR_OUT_OF_RANGE;
            if (img->compute_writable &&
                (img->storage_slot == 0 || img->storage_slot >= METAL_BINDLESS_STORAGE_IMG_CAP))
                return OPTICS_GFX_ERROR_OUT_OF_RANGE;

            const MTLPixelFormat pf = metal_pixel_format(img->format);
            if (pf == MTLPixelFormatInvalid)
                return OPTICS_GFX_ERROR_UNSUPPORTED;

            OpticsMetalBindlessTexture *mt =
                img->tex->resource ? (__bridge OpticsMetalBindlessTexture *)img->tex->resource
                                   : nil;
            if (!mt || mt->width != img->width || mt->height != img->height ||
                mt->format != img->format || mt->compute_writable != img->compute_writable) {
                native_bindless_texture_destroy(img->tex);
                MTLTextureDescriptor *td =
                    [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:pf
                                                                       width:img->width
                                                                      height:img->height
                                                                   mipmapped:NO];
                td.storageMode = MTLStorageModeShared;
                td.usage = MTLTextureUsageShaderRead |
                           (img->compute_writable ? MTLTextureUsageShaderWrite : 0);
                id<MTLTexture> tex = [d->gpu newTextureWithDescriptor:td];
                if (!tex)
                    return OPTICS_GFX_ERROR_OUT_OF_MEMORY;

                mt = [OpticsMetalBindlessTexture new];
                mt->owner = d;
                mt->tex = tex;
                mt->sampled_slot = img->sampled_slot;
                mt->storage_slot = img->storage_slot;
                mt->width = img->width;
                mt->height = img->height;
                mt->format = img->format;
                mt->compute_writable = img->compute_writable;
                img->tex->resource = (__bridge_retained void *)mt;
                [d->compute_residency addAllocation:tex];
                d->residency_dirty = true;
            }

            heap->sampled[img->sampled_slot] = mt->tex.gpuResourceID;
            if (img->compute_writable)
                heap->storage[img->storage_slot] = mt->tex.gpuResourceID;

            if (img->cpu_dirty && img->pixels) {
                [mt->tex replaceRegion:MTLRegionMake2D(0, 0, img->width, img->height)
                           mipmapLevel:0
                             withBytes:img->pixels
                           bytesPerRow:(NSUInteger)img->width * img->bpp];
            }
        }

        const size_t push_needed = dispatch_count * METAL_PUSH_STRIDE;
        if (d->push_buf.length < push_needed) {
            id<MTLBuffer> grown = [d->gpu newBufferWithLength:push_needed
                                                      options:MTLResourceStorageModeShared];
            if (!grown)
                return OPTICS_GFX_ERROR_OUT_OF_MEMORY;
            [d->compute_residency removeAllocation:d->push_buf];
            d->push_buf = grown;
            [d->compute_residency addAllocation:d->push_buf];
            d->residency_dirty = true;
        }
        uint8_t *push_dst = (uint8_t *)d->push_buf.contents;
        for (size_t i = 0; i < dispatch_count; ++i) {
            uint8_t *slot = push_dst + i * METAL_PUSH_STRIDE;
            memset(slot, 0, METAL_PUSH_STRIDE);
            if (dispatches[i].push_bytes && dispatches[i].push_constants)
                memcpy(slot, dispatches[i].push_constants, dispatches[i].push_bytes);
        }

        if (d->residency_dirty) {
            [d->compute_residency commit];
            d->residency_dirty = false;
        }

        [d->compute_alloc reset];
        id<MTL4CommandBuffer> cmd = d->compute_cmd;
        [cmd beginCommandBufferWithAllocator:d->compute_alloc];
        [cmd useResidencySet:d->compute_residency];
        id<MTL4ComputeCommandEncoder> encoder = [cmd computeCommandEncoder];
        if (!encoder) {
            [cmd endCommandBuffer];
            return OPTICS_GFX_ERROR_BACKEND_FAILURE;
        }
        [d->compute_args setAddress:d->bindless_heap.gpuAddress atIndex:0];
        for (size_t i = 0; i < dispatch_count; ++i) {
            if (i > 0) {
                [encoder barrierAfterEncoderStages:MTLStageDispatch
                               beforeEncoderStages:MTLStageDispatch
                                 visibilityOptions:MTL4VisibilityOptionDevice];
            }
            OpticsMetalBindlessPipeline *p =
                (__bridge OpticsMetalBindlessPipeline *)dispatches[i].pipeline;
            [d->compute_args setAddress:d->push_buf.gpuAddress + (uint64_t)i * METAL_PUSH_STRIDE
                                atIndex:1];
            [encoder setComputePipelineState:p->pso];
            [encoder setArgumentTable:d->compute_args];
            [encoder dispatchThreadgroups:MTLSizeMake(dispatches[i].group_x, dispatches[i].group_y,
                                                      dispatches[i].group_z)
                    threadsPerThreadgroup:p->threadgroup_size];
        }
        [encoder endEncoding];
        [cmd endCommandBuffer];
        return metal_commit_sync(d, cmd);
    }
}
