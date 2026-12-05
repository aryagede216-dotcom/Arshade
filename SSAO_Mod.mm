#import <Foundation/Foundation.h>
#import <UIKit/UIKit.h>
#import <Metal/Metal.h>
#import <QuartzCore/QuartzCore.h>
#import <objc/runtime.h>
#include <dlfcn.h>
#include <stdio.h>

// ============================================================================
// State & Uniforms
// ============================================================================
static bool  g_shaderEnabled    = false;
static float g_aoIntensity      = 1.25f;
static float g_aoRadius         = 0.95f;
static float g_bloomIntensity   = 0.45f;
static float g_gradingIntensity = 0.80f;
static float g_saturation       = 1.08f;
static float g_vignette         = 0.25f;
static float g_sharpness        = 0.30f;
static float g_tonemap          = 0.35f;
static float g_motionBlur       = 0.00f;
static float g_velX             = 0.00f;
static float g_velY             = 0.00f;
static float g_speedFactor      = 0.00f;

static volatile int g_drawnFrames = 0;
static int  g_lastW = 0;
static int  g_lastH = 0;
static char g_statusStr[64]    = "Siap";
static char g_debugBuffer[256] = "";

// 16 float = 64 byte (16-byte aligned untuk Metal constant buffer)
struct ShaderUniforms {
    float aoIntensity;
    float aoRadius;
    float bloomIntensity;
    float gradingIntensity;
    float resX;
    float resY;
    float saturation;
    float vignette;
    float sharpness;
    float tonemap;
    float motionBlur;
    float velX;
    float velY;
    float speedFactor;
    float _pad0;
    float _pad1;
};

static id<MTLDevice>              g_mtlDevice    = nil;
static id<MTLRenderPipelineState> g_aoPipeline   = nil;
static id<MTLRenderPipelineState> g_compPipeline = nil;
static MTLPixelFormat             g_mtlFormat    = MTLPixelFormatInvalid;
static id<MTLTexture>             g_mtlCopyTex   = nil;
static id<MTLTexture>             g_mtlAOTex     = nil;
static NSUInteger                 g_mtlW         = 0;
static NSUInteger                 g_mtlH         = 0;

// ============================================================================
// Metal Shader (ENB Dual-Scale Occlusion + Anti-Halo Silhouette Rejection)
// ============================================================================
static const char kMetalShaderCStr[] = R"METAL(
#include <metal_stdlib>
using namespace metal;

struct Uniforms {
    float aoIntensity;
    float aoRadius;
    float bloomIntensity;
    float gradingIntensity;
    float resX;
    float resY;
    float saturation;
    float vignette;
    float sharpness;
    float tonemap;
    float motionBlur;
    float velX;
    float velY;
    float speedFactor;
    float _pad0;
    float _pad1;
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

inline float ignNoise(float2 pos) {
    return fract(52.9829189 * fract(dot(pos, float2(0.06711056, 0.00583715))));
}

inline half3 acesFilm(half3 x) {
    return saturate((x * (2.51h * x + 0.03h)) / (x * (2.43h * x + 0.59h) + 0.14h));
}

// Deteksi garis tipis 1-piksel (teks chat, radar, ikon HUD, kabel tipis)
inline bool isThinHUDStroke(texture2d<half> tex, sampler s, float2 uv, float2 texel, half cLuma) {
    half nL = getLuma(tex.sample(s, uv + float2(-texel.x, 0.0)).rgb);
    half nR = getLuma(tex.sample(s, uv + float2( texel.x, 0.0)).rgb);
    half nD = getLuma(tex.sample(s, uv + float2(0.0, -texel.y)).rgb);
    half nU = getLuma(tex.sample(s, uv + float2(0.0,  texel.y)).rgb);
    bool horzLine = (abs(nL - cLuma) > 0.52h && abs(nR - cLuma) > 0.52h);
    bool vertLine = (abs(nD - cLuma) > 0.52h && abs(nU - cLuma) > 0.52h);
    half maxJump = max(max(abs(nL - cLuma), abs(nR - cLuma)), max(abs(nD - cLuma), abs(nU - cLuma)));
    return (horzLine || vertLine || maxJump > 0.72h);
}

// PASS 1: ENB-Style Dual-Scale Ambient Occlusion dengan Anti-Halo Rejection
fragment half4 fs_ao_pass(VertexOut in [[stage_in]],
                          texture2d<half> colorTex [[texture(0)]],
                          constant Uniforms& u [[buffer(0)]]) {
    constexpr sampler s(mag_filter::linear, min_filter::linear, address::clamp_to_edge);

    float2 uv = in.uv;
    half centerLuma = getLuma(colorTex.sample(s, uv).rgb);
    float2 texel = float2(1.0 / max(u.resX, 1.0), 1.0 / max(u.resY, 1.0));

    half isHUD = isThinHUDStroke(colorTex, s, uv, texel, centerLuma) ? 1.0h : 0.0h;
    if (isHUD > 0.5h || u.aoIntensity <= 0.01) {
        return half4(0.0h, centerLuma, isHUD, 1.0h);
    }

    // Permukaan sangat terang (langit, kaus putih, pantulan matahari) tidak diberi bayangan kotor
    half brightSurfaceFade = 1.0h - smoothstep(0.56h, 0.78h, centerLuma);
    if (brightSurfaceFade <= 0.01h) {
        return half4(0.0h, centerLuma, isHUD, 1.0h);
    }

    float scale = max(u.resY, 1.0) / 1080.0;
    float tightRadius = max(3.0, u.aoRadius * 7.5 * scale);
    float wideRadius  = max(10.0, u.aoRadius * 28.0 * scale);

    half normFactor = 1.0h / max(centerLuma + 0.13h, 0.18h);
    float angle0 = ignNoise(in.position.xy) * 6.2831853;

    half contactAO = 0.0h;
    half broadAO   = 0.0h;
    half brightNeighbors = 0.0h;

    for (int i = 0; i < 24; i++) {
        float fi = float(i);
        float t = (fi + 0.5) / 24.0;
        float r = sqrt(t);
        float th = fi * 2.3999632 + angle0;
        float2 dir = float2(cos(th), sin(th));

        float rad = (i < 12) ? (tightRadius * (r * 1.414)) : (wideRadius * r);
        float2 sUV = clamp(uv + dir * texel * rad, float2(0.002), float2(0.998));
        half sLuma = getLuma(colorTex.sample(s, sUV).rgb);

        // Cegah langit terang (luma > 0.65) menimbulkan bayangan halo pada karakter/kabel
        half nonSkyWeight = 1.0h - smoothstep(0.62h, 0.80h, sLuma);

        half rawJump = sLuma - centerLuma;
        half diff = rawJump * normFactor;

        if (diff > 0.015h && nonSkyWeight > 0.01h) {
            // Tolak lompatan kontras ekstrem (batas tepi objek vs latar belakang)
            half edgeReject = 1.0h - smoothstep(0.32h, 0.55h, rawJump);

            if (i < 12) {
                half w = smoothstep(0.015h, 0.36h, diff) * nonSkyWeight * edgeReject;
                contactAO += w * half(1.0 - 0.35 * r);
            } else {
                half w = smoothstep(0.020h, 0.45h, diff) * nonSkyWeight * edgeReject;
                broadAO += w * half(1.0 - 0.45 * r);
            }
        }
        brightNeighbors += smoothstep(0.60h, 0.84h, sLuma);
    }

    contactAO /= 12.0h;
    broadAO   /= 12.0h;

    half rawAO = contactAO * 0.78h + broadAO * 0.66h;
    half shapedAO = pow(saturate(rawAO), 0.86h) * half(u.aoIntensity * 1.62) * brightSurfaceFade;

    // Redam area sekitar langit terang di bagian atas/tengah layar
    half avgBright = brightNeighbors / 24.0h;
    half skySuppress = 1.0h - smoothstep(0.30h, 0.62h, avgBright);
    half topEdgeFade = smoothstep(0.015h, 0.08h, half(uv.y));

    half occlusion = clamp(shapedAO * skySuppress * topEdgeFade, 0.0h, 0.84h);
    return half4(occlusion, centerLuma, isHUD, 1.0h);
}

// PASS 2: Komposit Utama
fragment half4 fs_composite_pass(VertexOut in [[stage_in]],
                                 texture2d<half> colorTex [[texture(0)]],
                                 texture2d<half> aoTex [[texture(1)]],
                                 constant Uniforms& u [[buffer(0)]]) {
    constexpr sampler s(mag_filter::linear, min_filter::linear, address::clamp_to_edge);

    float2 uv = in.uv;
    float2 texel = float2(1.0 / max(u.resX, 1.0), 1.0 / max(u.resY, 1.0));
    float scale = max(u.resY, 1.0) / 1080.0;

    half4 base = colorTex.sample(s, uv);
    half baseLuma = getLuma(base.rgb);
    bool useAO = (u.aoIntensity > 0.01);

    half4 aoC = half4(0.0h);
    bool centerIsHUD = false;
    if (useAO) {
        aoC = aoTex.sample(s, uv);
        centerIsHUD = (aoC.b > 0.35h);
    } else {
        centerIsHUD = isThinHUDStroke(colorTex, s, uv, texel, baseLuma);
    }

    if (centerIsHUD) return base;

    half3 col = base.rgb;
    float noise = ignNoise(in.position.xy);

    // 1. Motion Blur (jika aktif)
    if (u.motionBlur > 0.01) {
        float2 centerDir = uv - 0.5;
        float dist = length(centerDir);
        float radialMask = smoothstep(0.18, 0.88, dist);
        radialMask *= radialMask;

        float2 rawVec = float2(u.velX, u.velY) * 0.040
                      + centerDir * (u.speedFactor * 0.060 * radialMask);
        rawVec *= u.motionBlur;

        float rawLen = length(rawVec);
        float maxLen = 0.060;
        float compLen = (rawLen > 1e-5) ? (rawLen / (1.0 + rawLen / maxLen)) : 0.0;
        float2 blurVec = (rawLen > 1e-5) ? (rawVec * (compLen / rawLen)) : float2(0.0);

        if (compLen > 0.0012) {
            half3 mbAccum = col;
            half mbWeight = 1.0h;
            float jitter = noise - 0.5;

            for (int i = 1; i <= 8; i++) {
                float t = (float(i) + jitter * 0.70) / 8.5;
                float2 sUV = clamp(uv - blurVec * t, float2(0.002), float2(0.998));
                half3 sc = colorTex.sample(s, sUV).rgb;
                if (abs(getLuma(sc) - baseLuma) < 0.65h) {
                    half w = half(0.5 + 0.5 * cos(t * 3.14159265));
                    mbAccum += sc * w;
                    mbWeight += w;
                }
            }
            col = mbAccum / mbWeight;
        }
    }

    // 2. 9-Tap Luma-Locked Bilateral ENB Ambient Occlusion (Mencegah halo bleed)
    if (useAO) {
        constexpr float2 o8[8] = {
            float2( 2.0,  0.0), float2(-2.0,  0.0), float2( 0.0,  2.0), float2( 0.0, -2.0),
            float2( 1.5,  1.5), float2(-1.5,  1.5), float2( 1.5, -1.5), float2(-1.5, -1.5)
        };
        half centerLock = exp(-max(0.0h, abs(aoC.g - baseLuma) - 0.025h) * 34.0h);
        half ao = aoC.r * centerLock * 1.6h;
        half wsum = 1.6h;
        for (int i = 0; i < 8; i++) {
            half4 a = aoTex.sample(s, clamp(uv + o8[i] * texel, float2(0.002), float2(0.998)));
            half spatialW = (i < 4) ? 1.0h : 0.75h;
            half lumaDiff = max(0.0h, abs(a.g - baseLuma) - 0.025h);
            half w = (a.b > 0.35h) ? 0.0h : (exp(-lumaDiff * 34.0h) * spatialW);
            ao += a.r * w;
            wsum += w;
        }
        half finalAO = saturate(ao / wsum);
        half aoDarken = pow(max(1.0h - finalAO, 0.08h), 1.28h);
        half3 shadowRich = pow(max(col, half3(0.0001h)), half3(1.0h + finalAO * 0.36h));
        col = mix(col, shadowRich, saturate(finalAO * 1.15h)) * aoDarken;
    }

    // 3. Adaptive Sharpen
    if (u.sharpness > 0.01) {
        half3 nL = colorTex.sample(s, uv + float2(-texel.x, 0.0)).rgb;
        half3 nR = colorTex.sample(s, uv + float2( texel.x, 0.0)).rgb;
        half3 nD = colorTex.sample(s, uv + float2(0.0, -texel.y)).rgb;
        half3 nU = colorTex.sample(s, uv + float2(0.0,  texel.y)).rgb;
        half3 blur = 0.25h * (nL + nR + nD + nU);
        half edgeMag = abs(baseLuma - getLuma(blur));
        half edgeGuard = 1.0h - smoothstep(0.20h, 0.55h, edgeMag);
        half3 detail = clamp(base.rgb - blur, -0.14h, 0.14h);
        col += detail * half(u.sharpness * 1.25) * edgeGuard;
    }

    // 4. Bloom Anti-Sky
    if (u.bloomIntensity > 0.01) {
        constexpr float2 dirs[4]  = { float2(1.0, 0.0), float2(-1.0, 0.0), float2(0.0, 1.0), float2(0.0, -1.0) };
        constexpr float2 rots[3]  = { float2(1.0, 0.0), float2(0.8660, 0.5), float2(0.5, 0.8660) };
        constexpr float radii[3]  = { 6.0, 15.0, 32.0 };
        constexpr float ringW[3]  = { 1.0, 0.85, 0.65 };
        half3 acc = half3(0.0h);
        half wsum = 0.0h;
        half lumaSum = 0.0h;
        for (int ring = 0; ring < 3; ring++) {
            float2 rt = rots[ring];
            half rw = half(ringW[ring]);
            for (int i = 0; i < 4; i++) {
                float2 d = dirs[i];
                float2 dd = float2(d.x * rt.x - d.y * rt.y, d.x * rt.y + d.y * rt.x);
                float2 tuv = clamp(uv + dd * (radii[ring] * scale) * texel, float2(0.002), float2(0.998));
                half3 c = colorTex.sample(s, tuv).rgb;
                half l = getLuma(c);
                acc += c * smoothstep(0.76h, 0.98h, l) * rw;
                wsum += rw;
                lumaSum += l;
            }
        }
        half avgL = lumaSum / 12.0h;
        half skySuppress = 1.0h - smoothstep(0.42h, 0.68h, avgL);
        half baseGuard   = 1.0h - smoothstep(0.55h, 0.82h, baseLuma);
        half3 bloomAdd   = (acc / wsum) * half(u.bloomIntensity * 2.4) * skySuppress * baseGuard;
        col += bloomAdd * (1.0h - col);
    }

    // 5. Filmic ACES Tonemap
    if (u.tonemap > 0.01) {
        col = mix(col, acesFilm(col * 1.04h), half(saturate(u.tonemap)));
    }

    // 6. Color Grading
    if (u.gradingIntensity > 0.01) {
        half g = half(u.gradingIntensity);
        half3 graded = (col - 0.5h) * (1.0h + 0.16h * g) + 0.5h;
        half l = getLuma(col);
        half3 tint = mix(half3(0.96h, 1.0h, 1.04h), half3(1.04h, 1.0h, 0.95h), smoothstep(0.25h, 0.75h, l));
        graded *= mix(half3(1.0h), tint, saturate(0.45h * g));
        col = mix(col, saturate(graded), saturate(g * 0.75h));
    }

    // 7. Saturation & Vignette
    col = mix(half3(getLuma(col)), col, half(u.saturation));

    if (u.vignette > 0.01) {
        half d = half(length((uv - 0.5) * 1.4142));
        half v = smoothstep(0.38h, 1.0h, d);
        col *= 1.0h - half(u.vignette) * v * v * 0.65h;
    }

    col += half((noise - 0.5) / 255.0);

    return half4(saturate(col), base.a);
}
)METAL";

// ============================================================================
// Pipeline & Resource Setup
// ============================================================================
static bool SetupMetalPipelines(id<MTLDevice> device, MTLPixelFormat format, NSUInteger w, NSUInteger h) {
    if (!device || format == MTLPixelFormatInvalid || w < 4 || h < 4) return false;

    if (!g_aoPipeline || !g_compPipeline || g_mtlFormat != format) {
        NSError *err = nil;
        NSString *src = [NSString stringWithUTF8String:kMetalShaderCStr];
        id<MTLLibrary> lib = [device newLibraryWithSource:src options:nil error:&err];
        if (!lib) {
            snprintf(g_statusStr, sizeof(g_statusStr), "Shader gagal compile");
            return false;
        }
        id<MTLFunction> vs     = [lib newFunctionWithName:@"vs_main"];
        id<MTLFunction> fsAO   = [lib newFunctionWithName:@"fs_ao_pass"];
        id<MTLFunction> fsComp = [lib newFunctionWithName:@"fs_composite_pass"];
        if (!vs || !fsAO || !fsComp) return false;

        Class descCls = objc_getClass("MTLRenderPipelineDescriptor");
        if (!descCls) return false;

        MTLRenderPipelineDescriptor *aoDesc = [[descCls alloc] init];
        aoDesc.vertexFunction = vs;
        aoDesc.fragmentFunction = fsAO;
        aoDesc.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
        g_aoPipeline = [device newRenderPipelineStateWithDescriptor:aoDesc error:&err];

        MTLRenderPipelineDescriptor *compDesc = [[descCls alloc] init];
        compDesc.vertexFunction = vs;
        compDesc.fragmentFunction = fsComp;
        compDesc.colorAttachments[0].pixelFormat = format;
        g_compPipeline = [device newRenderPipelineStateWithDescriptor:compDesc error:&err];

        if (!g_aoPipeline || !g_compPipeline) return false;
        g_mtlFormat = format;
    }

    if (!g_mtlCopyTex || !g_mtlAOTex || g_mtlW != w || g_mtlH != h || g_mtlCopyTex.pixelFormat != format) {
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

        g_mtlW = w;
        g_mtlH = h;
    }

    return (g_aoPipeline != nil && g_compPipeline != nil && g_mtlCopyTex != nil && g_mtlAOTex != nil);
}

static void ProcessMetalDrawable(id<MTLCommandBuffer> cmdBuf, id<MTLDrawable> drawable) {
    if (!g_shaderEnabled || !cmdBuf || !drawable) return;
    if (![(id)drawable respondsToSelector:@selector(texture)]) return;

    @autoreleasepool {
        id<MTLTexture> targetTex = [(id<CAMetalDrawable>)drawable texture];
        if (!targetTex) return;

        NSUInteger w = targetTex.width;
        NSUInteger h = targetTex.height;
        g_lastW = (int)w;
        g_lastH = (int)h;

        if (!SetupMetalPipelines(cmdBuf.device, targetTex.pixelFormat, w, h)) return;

        Class rpdCls = objc_getClass("MTLRenderPassDescriptor");
        if (!rpdCls) return;

        bool runAOPass = (g_aoIntensity > 0.01f);

        id<MTLBlitCommandEncoder> blit = [cmdBuf blitCommandEncoder];
        if (!blit) return;
        [blit copyFromTexture:targetTex sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0)
                   sourceSize:MTLSizeMake(w, h, 1) toTexture:g_mtlCopyTex destinationSlice:0 destinationLevel:0 destinationOrigin:MTLOriginMake(0, 0, 0)];
        [blit endEncoding];

        ShaderUniforms u = {
            g_aoIntensity, g_aoRadius, g_bloomIntensity, g_gradingIntensity,
            (float)w, (float)h, g_saturation, g_vignette,
            g_sharpness, g_tonemap, g_motionBlur, g_velX,
            g_velY, g_speedFactor, 0.0f, 0.0f
        };

        if (runAOPass) {
            MTLRenderPassDescriptor *aoRPD = [rpdCls renderPassDescriptor];
            aoRPD.colorAttachments[0].texture = g_mtlAOTex;
            aoRPD.colorAttachments[0].loadAction = MTLLoadActionDontCare;
            aoRPD.colorAttachments[0].storeAction = MTLStoreActionStore;
            id<MTLRenderCommandEncoder> aoEnc = [cmdBuf renderCommandEncoderWithDescriptor:aoRPD];
            if (!aoEnc) return;
            [aoEnc setRenderPipelineState:g_aoPipeline];
            [aoEnc setFragmentTexture:g_mtlCopyTex atIndex:0];
            [aoEnc setFragmentBytes:&u length:sizeof(u) atIndex:0];
            [aoEnc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
            [aoEnc endEncoding];
        }

        MTLRenderPassDescriptor *compRPD = [rpdCls renderPassDescriptor];
        compRPD.colorAttachments[0].texture = targetTex;
        compRPD.colorAttachments[0].loadAction = MTLLoadActionDontCare;
        compRPD.colorAttachments[0].storeAction = MTLStoreActionStore;
        id<MTLRenderCommandEncoder> compEnc = [cmdBuf renderCommandEncoderWithDescriptor:compRPD];
        if (!compEnc) return;
        [compEnc setRenderPipelineState:g_compPipeline];
        [compEnc setFragmentTexture:g_mtlCopyTex atIndex:0];
        [compEnc setFragmentTexture:g_mtlAOTex atIndex:1];
        [compEnc setFragmentBytes:&u length:sizeof(u) atIndex:0];
        [compEnc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        [compEnc endEncoding];

        g_drawnFrames++;
        snprintf(g_statusStr, sizeof(g_statusStr), runAOPass ? "Metal ENB-AO (Anti-Halo)" : "Ringan (1-Pass)");
    }
}

// ============================================================================
// C Exports & Present Drawable Hooks (Aman untuk AppleMetalGLRenderer)
// ============================================================================
extern "C" {
    __attribute__((visibility("default"))) void SetSSAOEnabled(bool enabled)    { g_shaderEnabled = enabled; }
    __attribute__((visibility("default"))) void SetSSAOIntensity(float val)     { g_aoIntensity = val; }
    __attribute__((visibility("default"))) void SetSSAORadius(float val)        { g_aoRadius = val; }
    __attribute__((visibility("default"))) void SetBloomIntensity(float val)    { g_bloomIntensity = val; }
    __attribute__((visibility("default"))) void SetGradingIntensity(float val)  { g_gradingIntensity = val; }
    __attribute__((visibility("default"))) void SetSaturation(float val)        { g_saturation = val; }
    __attribute__((visibility("default"))) void SetVignette(float val)          { g_vignette = val; }
    __attribute__((visibility("default"))) void SetSharpness(float val)         { g_sharpness = val; }
    __attribute__((visibility("default"))) void SetTonemap(float val)           { g_tonemap = val; }
    __attribute__((visibility("default"))) void SetMotionBlur(float val)        { g_motionBlur = val; }
    __attribute__((visibility("default"))) void SetMotionVelocity(float vx, float vy, float speed) {
        g_velX = vx;
        g_velY = vy;
        g_speedFactor = speed;
    }
    __attribute__((visibility("default"))) const char* GetSSAODebugInfo() {
        snprintf(g_debugBuffer, sizeof(g_debugBuffer), "Draw:%d | %dx%d | %s",
                 g_drawnFrames, g_lastW, g_lastH, g_statusStr);
        return g_debugBuffer;
    }
}

static IMP orig_presentDrawable = NULL;
static IMP orig_presentDrawableAtTime = NULL;
static IMP orig_presentDrawableAfterMin = NULL;

static void hooked_presentDrawable(id self, SEL _cmd, id<MTLDrawable> drawable) {
    ProcessMetalDrawable((id<MTLCommandBuffer>)self, drawable);
    if (orig_presentDrawable) ((void (*)(id, SEL, id<MTLDrawable>))orig_presentDrawable)(self, _cmd, drawable);
}
static void hooked_presentDrawableAtTime(id self, SEL _cmd, id<MTLDrawable> drawable, CFTimeInterval time) {
    ProcessMetalDrawable((id<MTLCommandBuffer>)self, drawable);
    if (orig_presentDrawableAtTime) ((void (*)(id, SEL, id<MTLDrawable>, CFTimeInterval))orig_presentDrawableAtTime)(self, _cmd, drawable, time);
}
static void hooked_presentDrawableAfterMin(id self, SEL _cmd, id<MTLDrawable> drawable, CFTimeInterval dur) {
    ProcessMetalDrawable((id<MTLCommandBuffer>)self, drawable);
    if (orig_presentDrawableAfterMin) ((void (*)(id, SEL, id<MTLDrawable>, CFTimeInterval))orig_presentDrawableAfterMin)(self, _cmd, drawable, dur);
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
                    Method m1 = class_getInstanceMethod(cbCls, @selector(presentDrawable:));
                    if (m1) { orig_presentDrawable = method_getImplementation(m1); method_setImplementation(m1, (IMP)hooked_presentDrawable); }
                    Method m2 = class_getInstanceMethod(cbCls, @selector(presentDrawable:atTime:));
                    if (m2) { orig_presentDrawableAtTime = method_getImplementation(m2); method_setImplementation(m2, (IMP)hooked_presentDrawableAtTime); }
                    Method m3 = class_getInstanceMethod(cbCls, @selector(presentDrawable:afterMinimumDuration:));
                    if (m3) { orig_presentDrawableAfterMin = method_getImplementation(m3); method_setImplementation(m3, (IMP)hooked_presentDrawableAfterMin); }
                }
            }
        }
    }
}
