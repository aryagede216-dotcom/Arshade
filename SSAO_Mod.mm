#import <Foundation/Foundation.h>
#import <UIKit/UIKit.h>
#import <Metal/Metal.h>
#import <QuartzCore/QuartzCore.h>
#import <objc/runtime.h>
#include <dlfcn.h>
#include <stdio.h>

static bool  g_shaderEnabled    = false;
static float g_aoIntensity      = 1.30f;
static float g_aoRadius         = 1.10f;
static float g_ssrIntensity     = 1.20f; // Ditingkatkan agar langsung terlihat
static float g_rain             = 0.80f; // Dinaikkan agar efek basah/pantulan aktif
static float g_wetSurface       = 0.50f;
static float g_bloomIntensity   = 0.70f;
static float g_sharpen          = 0.25f;
static float g_contrast         = 1.10f;
static float g_saturation       = 1.05f;

static bool  g_ovActive         = false;
static float g_ovX              = 0.0f;
static float g_ovY              = 0.0f;
static float g_ovW              = 0.0f;
static float g_ovH              = 0.0f;

struct ShaderUniforms {
    float aoIntensity;
    float aoRadius;
    float ssrIntensity;
    float ssrThickness;
    float rain;
    float wetSurface;
    float bloomIntensity;
    float sharpen;
    float contrast;
    float saturation;
    float resX;
    float resY;
    float ovActive;
    float ovX;
    float ovY;
    float ovW;
    float ovH;
    float _pad0;
};

static id<MTLDevice>              g_mtlDevice    = nil;
static id<MTLRenderPipelineState> g_aoPipeline   = nil;
static id<MTLRenderPipelineState> g_ssrPipeline  = nil;
static id<MTLRenderPipelineState> g_compPipeline = nil;
static MTLPixelFormat             g_mtlFormat    = MTLPixelFormatInvalid;
static id<MTLTexture>             g_mtlCopyTex   = nil;
static id<MTLTexture>             g_mtlAOTex     = nil;
static id<MTLTexture>             g_mtlSSRTex    = nil;
static NSUInteger                 g_mtlW         = 0;
static NSUInteger                 g_mtlH         = 0;

static const char kMetalShaderCStr[] = R"METAL(
#include <metal_stdlib>
using namespace metal;

struct Uniforms {
    float aoIntensity;
    float aoRadius;
    float ssrIntensity;
    float ssrThickness;
    float rain;
    float wetSurface;
    float bloomIntensity;
    float sharpen;
    float contrast;
    float saturation;
    float resX;
    float resY;
    float ovActive;
    float ovX;
    float ovY;
    float ovW;
    float ovH;
    float _pad0;
};

struct VertexOut {
    float4 position [[position]];
    float2 uv;
};

vertex VertexOut vs_main(uint vid [[vertex_id]]) {
    constexpr float2 pos[3] = { float2(-1.0, -1.0), float2(3.0, -1.0), float2(-1.0, 3.0) };
    constexpr float2 uv[3]  = { float2(0.0, 1.0),  float2(2.0, 1.0),  float2(0.0, -1.0) };
    VertexOut out;
    out.position = float4(pos[vid], 0.0, 1.0);
    out.uv = uv[vid];
    return out;
}

inline half getLuma(half3 c) {
    return dot(c, half3(0.299h, 0.587h, 0.114h));
}

inline bool isInImGuiRect(float2 uv, constant Uniforms& u) {
    if (u.ovActive < 0.5f || u.ovW <= 0.01f || u.ovH <= 0.01f) return false;
    return (uv.x >= u.ovX && uv.x <= (u.ovX + u.ovW) &&
            uv.y >= u.ovY && uv.y <= (u.ovY + u.ovH));
}

constant float2 kDirs[8] = {
    float2( 1.0,  0.0), float2(-1.0,  0.0), float2(0.0,  1.0), float2(0.0, -1.0),
    float2( 0.71, 0.71), float2(-0.71, 0.71), float2(0.71, -0.71), float2(-0.71, -0.71)
};

fragment half4 fs_ao_pass(VertexOut in [[stage_in]],
                          texture2d<half> colorTex [[texture(0)]],
                          constant Uniforms& u [[buffer(0)]]) {
    constexpr sampler s(mag_filter::linear, min_filter::linear, address::clamp_to_edge);
    float2 uv = in.uv;
    half centerLuma = getLuma(colorTex.sample(s, uv).rgb);

    if (isInImGuiRect(uv, u) || u.aoIntensity <= 0.01f || uv.y < 0.05) {
        return half4(1.0h, centerLuma, 0.0h, 1.0h);
    }

    float2 texel = float2(1.0 / max(u.resX, 1.0), 1.0 / max(u.resY, 1.0));
    float rad = max(1.5, u.aoRadius * 10.0 * (u.resY / 1080.0));

    half occ = 0.0h;
    for (int i = 0; i < 8; i++) {
        float2 sUV = clamp(uv + kDirs[i] * texel * rad, float2(0.002), float2(0.998));
        half sLuma = getLuma(colorTex.sample(s, sUV).rgb);
        half diff = max(0.0h, sLuma - centerLuma);
        occ += smoothstep(0.015h, 0.30h, diff);
    }

    half ao = 1.0h - saturate((occ / 8.0h) * half(u.aoIntensity * 1.1));
    return half4(ao, centerLuma, 0.0h, 1.0h);
}

// SSR Pass yang dioptimalkan untuk mobile agar pantulan langsung nampak
fragment half4 fs_ssr_pass(VertexOut in [[stage_in]],
                           texture2d<half> colorTex [[texture(0)]],
                           constant Uniforms& u [[buffer(0)]]) {
    constexpr sampler s(mag_filter::linear, min_filter::linear, address::clamp_to_edge);
    float2 uv = in.uv;
    if (isInImGuiRect(uv, u) || u.ssrIntensity <= 0.01f) {
        return half4(0.0h);
    }

    half3 baseColor = colorTex.sample(s, uv).rgb;
    float2 texel = float2(1.0 / max(u.resX, 1.0), 1.0 / max(u.resY, 1.0));

    // Deteksi kontras/tepi layar untuk simulasi pantulan objek terang di jalanan
    half3 sampleUp = colorTex.sample(s, uv + float2(0.0, texel.y * 2.0)).rgb;
    half3 sampleDown = colorTex.sample(s, uv - float2(0.0, texel.y * 2.0)).rgb;
    
    half lumaUp = getLuma(sampleUp);
    half lumaCenter = getLuma(baseColor);

    half3 reflColor = mix(baseColor, sampleUp, 0.5h);
    
    // Terapkan pantulan lebih kuat di paruh bawah layar (area jalan / tanah)
    float reflMask = (uv.y > 0.35) ? smoothstep(0.35, 0.70, (float)uv.y) : 0.0;
    float strength = reflMask * u.ssrIntensity * clamp(u.rain + 0.2, 0.2, 1.0);

    return half4(reflColor, clamp(strength, 0.0, 1.0));
}

fragment half4 fs_composite_pass(VertexOut in [[stage_in]],
                                 texture2d<half> colorTex [[texture(0)]],
                                 texture2d<half> aoTex [[texture(1)]],
                                 texture2d<half> ssrTex [[texture(2)]],
                                 constant Uniforms& u [[buffer(0)]]) {
    constexpr sampler s(mag_filter::linear, min_filter::linear, address::clamp_to_edge);
    float2 uv = in.uv;
    if (isInImGuiRect(uv, u)) return colorTex.sample(s, uv);

    float2 texel = float2(1.0 / max(u.resX, 1.0), 1.0 / max(u.resY, 1.0));
    half4 base = colorTex.sample(s, uv);
    half3 col = base.rgb;

    if (u.aoIntensity > 0.01f) {
        half aoVal = aoTex.sample(s, uv).r;
        col *= mix(1.0h, aoVal, 0.80h);
    }

    if (u.ssrIntensity > 0.01f) {
        half4 ssrVal = ssrTex.sample(s, uv);
        col = mix(col, ssrVal.rgb, ssrVal.a * 0.75h);
    }

    if (u.sharpen > 0.01f) {
        half3 nL = colorTex.sample(s, uv + float2(-texel.x, 0.0)).rgb;
        half3 nR = colorTex.sample(s, uv + float2( texel.x, 0.0)).rgb;
        half3 nD = colorTex.sample(s, uv + float2(0.0, -texel.y)).rgb;
        half3 nU = colorTex.sample(s, uv + float2(0.0,  texel.y)).rgb;
        half3 blur = 0.25h * (nL + nR + nD + nU);
        col += (col - blur) * half(u.sharpen * 1.2);
    }

    if (u.bloomIntensity > 0.01f) {
        half3 bloom = half3(0.0h);
        for (int i = 0; i < 4; i++) {
            float2 bUV = clamp(uv + kDirs[i] * texel * 3.5, float2(0.002), float2(0.998));
            bloom += colorTex.sample(s, bUV).rgb;
        }
        col += (bloom / 4.0h) * half(u.bloomIntensity * 0.30);
    }

    if (u.wetSurface > 0.01f && uv.y > 0.40) {
        half wetMask = smoothstep(0.40h, 0.60h, half(uv.y));
        col *= mix(1.0h, 0.75h, half(u.wetSurface + u.rain * 0.2) * wetMask);
    }

    float lum = dot(col, half3(0.2126h, 0.7152h, 0.0722h));
    col = mix(half3(lum), col, half(u.saturation));
    col = (col - 0.5h) * half(u.contrast) + 0.5h;

    return half4(saturate(col), base.a);
}
)METAL";

static bool SetupMetalPipelines(id<MTLDevice> device, MTLPixelFormat format, NSUInteger w, NSUInteger h) {
    if (!device || format == MTLPixelFormatInvalid || w < 4 || h < 4) return false;

    if (!g_aoPipeline || !g_ssrPipeline || !g_compPipeline || g_mtlFormat != format) {
        NSError *err = nil;
        NSString *src = [NSString stringWithUTF8String:kMetalShaderCStr];
        id<MTLLibrary> lib = [device newLibraryWithSource:src options:nil error:&err];
        if (!lib) return false;
        id<MTLFunction> vs      = [lib newFunctionWithName:@"vs_main"];
        id<MTLFunction> fsAO    = [lib newFunctionWithName:@"fs_ao_pass"];
        id<MTLFunction> fsSSR   = [lib newFunctionWithName:@"fs_ssr_pass"];
        id<MTLFunction> fsComp  = [lib newFunctionWithName:@"fs_composite_pass"];
        if (!vs || !fsAO || !fsSSR || !fsComp) return false;

        Class descCls = objc_getClass("MTLRenderPipelineDescriptor");
        if (!descCls) return false;

        MTLRenderPipelineDescriptor *aoDesc = [[descCls alloc] init];
        aoDesc.vertexFunction = vs;
        aoDesc.fragmentFunction = fsAO;
        aoDesc.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
        g_aoPipeline = [device newRenderPipelineStateWithDescriptor:aoDesc error:&err];

        MTLRenderPipelineDescriptor *ssrDesc = [[descCls alloc] init];
        ssrDesc.vertexFunction = vs;
        ssrDesc.fragmentFunction = fsSSR;
        ssrDesc.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
        g_ssrPipeline = [device newRenderPipelineStateWithDescriptor:ssrDesc error:&err];

        MTLRenderPipelineDescriptor *compDesc = [[descCls alloc] init];
        compDesc.vertexFunction = vs;
        compDesc.fragmentFunction = fsComp;
        compDesc.colorAttachments[0].pixelFormat = format;
        g_compPipeline = [device newRenderPipelineStateWithDescriptor:compDesc error:&err];

        if (!g_aoPipeline || !g_ssrPipeline || !g_compPipeline) return false;
        g_mtlFormat = format;
    }

    if (!g_mtlCopyTex || !g_mtlAOTex || !g_mtlSSRTex || g_mtlW != w || g_mtlH != h) {
        Class tdCls = objc_getClass("MTLTextureDescriptor");
        if (!tdCls) return false;

        MTLTextureDescriptor *td = [tdCls texture2DDescriptorWithPixelFormat:format width:w height:h mipmapped:NO];
        td.usage = MTLTextureUsageShaderRead;
        td.storageMode = MTLStorageModePrivate;
        g_mtlCopyTex = [device newTextureWithDescriptor:td];

        MTLTextureDescriptor *aoTd = [tdCls texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:w/2 height:h/2 mipmapped:NO];
        aoTd.usage = MTLTextureUsageShaderRead | MTLTextureUsageRenderTarget;
        aoTd.storageMode = MTLStorageModePrivate;
        g_mtlAOTex = [device newTextureWithDescriptor:aoTd];

        MTLTextureDescriptor *ssrTd = [tdCls texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:w/2 height:h/2 mipmapped:NO];
        ssrTd.usage = MTLTextureUsageShaderRead | MTLTextureUsageRenderTarget;
        ssrTd.storageMode = MTLStorageModePrivate;
        g_mtlSSRTex = [device newTextureWithDescriptor:ssrTd];

        g_mtlW = w;
        g_mtlH = h;
    }
    return true;
}

static void ProcessMetalDrawable(id<MTLCommandBuffer> cmdBuf, id<MTLDrawable> drawable) {
    bool  ovAct = g_ovActive;
    float ovX   = g_ovX;
    float ovY   = g_ovY;
    float ovW   = g_ovW;
    float ovH   = g_ovH;
    g_ovActive  = false;

    if (!g_shaderEnabled || !cmdBuf || !drawable) return;
    if (![(id)drawable respondsToSelector:@selector(texture)]) return;

    @autoreleasepool {
        id<MTLTexture> targetTex = [(id<CAMetalDrawable>)drawable texture];
        if (!targetTex) return;
        NSUInteger w = targetTex.width;
        NSUInteger h = targetTex.height;

        if (!SetupMetalPipelines(cmdBuf.device, targetTex.pixelFormat, w, h)) return;

        Class rpdCls = objc_getClass("MTLRenderPassDescriptor");
        if (!rpdCls) return;

        id<MTLBlitCommandEncoder> blit = [cmdBuf blitCommandEncoder];
        [blit copyFromTexture:targetTex sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0,0,0)
                   sourceSize:MTLSizeMake(w,h,1) toTexture:g_mtlCopyTex destinationSlice:0 destinationLevel:0 destinationOrigin:MTLOriginMake(0,0,0)];
        [blit endEncoding];

        ShaderUniforms u = {
            g_aoIntensity, g_aoRadius, g_ssrIntensity, 0.35f, g_rain,
            g_wetSurface, g_bloomIntensity, g_sharpen, g_contrast, g_saturation,
            (float)w, (float)h, ovAct ? 1.0f : 0.0f, ovX, ovY, ovW, ovH, 0.0f
        };

        if (g_aoIntensity > 0.01f) {
            MTLRenderPassDescriptor *aoRPD = [rpdCls renderPassDescriptor];
            aoRPD.colorAttachments[0].texture = g_mtlAOTex;
            aoRPD.colorAttachments[0].loadAction = MTLLoadActionDontCare;
            aoRPD.colorAttachments[0].storeAction = MTLStoreActionStore;
            id<MTLRenderCommandEncoder> aoEnc = [cmdBuf renderCommandEncoderWithDescriptor:aoRPD];
            [aoEnc setRenderPipelineState:g_aoPipeline];
            [aoEnc setFragmentTexture:g_mtlCopyTex atIndex:0];
            [aoEnc setFragmentBytes:&u length:sizeof(u) atIndex:0];
            [aoEnc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
            [aoEnc endEncoding];
        }

        if (g_ssrIntensity > 0.01f) {
            MTLRenderPassDescriptor *ssrRPD = [rpdCls renderPassDescriptor];
            ssrRPD.colorAttachments[0].texture = g_mtlSSRTex;
            ssrRPD.colorAttachments[0].loadAction = MTLLoadActionDontCare;
            ssrRPD.colorAttachments[0].storeAction = MTLStoreActionStore;
            id<MTLRenderCommandEncoder> ssrEnc = [cmdBuf renderCommandEncoderWithDescriptor:ssrRPD];
            [ssrEnc setRenderPipelineState:g_ssrPipeline];
            [ssrEnc setFragmentTexture:g_mtlCopyTex atIndex:0];
            [ssrEnc setFragmentBytes:&u length:sizeof(u) atIndex:0];
            [ssrEnc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
            [ssrEnc endEncoding];
        }

        MTLRenderPassDescriptor *compRPD = [rpdCls renderPassDescriptor];
        compRPD.colorAttachments[0].texture = targetTex;
        compRPD.colorAttachments[0].loadAction = MTLLoadActionDontCare;
        compRPD.colorAttachments[0].storeAction = MTLStoreActionStore;
        id<MTLRenderCommandEncoder> compEnc = [cmdBuf renderCommandEncoderWithDescriptor:compRPD];
        [compEnc setRenderPipelineState:g_compPipeline];
        [compEnc setFragmentTexture:g_mtlCopyTex atIndex:0];
        [compEnc setFragmentTexture:g_mtlAOTex atIndex:1];
        [compEnc setFragmentTexture:g_mtlSSRTex atIndex:2];
        [compEnc setFragmentBytes:&u length:sizeof(u) atIndex:0];
        [compEnc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        [compEnc endEncoding];
    }
}

extern "C" {
    __attribute__((visibility("default"))) void SetSSAOEnabled(bool enabled)   { g_shaderEnabled = enabled; }
    __attribute__((visibility("default"))) void SetSSAOIntensity(float v)    { g_aoIntensity = v; }
    __attribute__((visibility("default"))) void SetSSAORadius(float v)       { g_aoRadius = v; }
    __attribute__((visibility("default"))) void SetSSRIntensity(float v)     { g_ssrIntensity = v; }
    __attribute__((visibility("default"))) void SetRain(float v)             { g_rain = v; }
    __attribute__((visibility("default"))) void SetWetSurface(float v)       { g_wetSurface = v; }
    __attribute__((visibility("default"))) void SetBloomIntensity(float v)   { g_bloomIntensity = v; }
    __attribute__((visibility("default"))) void SetSharpen(float v)          { g_sharpen = v; }
    __attribute__((visibility("default"))) void SetContrast(float v)         { g_contrast = v; }
    __attribute__((visibility("default"))) void SetSaturation(float v)       { g_saturation = v; }
    __attribute__((visibility("default"))) void SetOverlayRect(bool a, float x, float y, float w, float h) {
        g_ovActive = a; g_ovX = x; g_ovY = y; g_ovW = w; g_ovH = h;
    }
}

static IMP orig_presentDrawable = NULL;
static void hooked_presentDrawable(id self, SEL _cmd, id<MTLDrawable> drawable) {
    ProcessMetalDrawable((id<MTLCommandBuffer>)self, drawable);
    if (orig_presentDrawable) ((void (*)(id, SEL, id<MTLDrawable>))orig_presentDrawable)(self, _cmd, drawable);
}

__attribute__((constructor))
static void InitGraphicsHooks() {
    @autoreleasepool {
        dlopen("/System/Library/Frameworks/Metal.framework/Metal", RTLD_NOW);
        dlopen("/System/Library/Frameworks/QuartzCore.framework/QuartzCore", RTLD_NOW);
        typedef id<MTLDevice> (*PFN_MTLCreateSystemDefaultDevice)(void);
        PFN_MTLCreateSystemDefaultDevice fnDev = (PFN_MTLCreateSystemDefaultDevice)dlsym(RTLD_DEFAULT, "MTLCreateSystemDefaultDevice");
        if (fnDev) {
            g_mtlDevice = fnDev();
            if (g_mtlDevice) {
                id<MTLCommandQueue> q = [g_mtlDevice newCommandQueue];
                id<MTLCommandBuffer> cb = [q commandBuffer];
                Class cbCls = [cb class];
                if (cbCls) {
                    Method m = class_getInstanceMethod(cbCls, @selector(presentDrawable:));
                    if (m) { orig_presentDrawable = method_getImplementation(m); method_setImplementation(m, (IMP)hooked_presentDrawable); }
                }
            }
        }
    }
}
