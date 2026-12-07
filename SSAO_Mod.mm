#import <Foundation/Foundation.h>
#import <UIKit/UIKit.h>
#import <Metal/Metal.h>
#import <QuartzCore/QuartzCore.h>
#import <objc/runtime.h>
#include <dlfcn.h>
#include <stdio.h>

// Kontrol Utama Native Depth SSAO
static bool  g_ssaoEnabled     = false;
static bool  g_blurEnabled     = true;
static float g_aoIntensity     = 1.45f; // Kekuatan bayangan ambient
static float g_aoRadius        = 0.75f; // Radius oklusi dalam ruang 3D (meter)
static float g_aoBias          = 0.045f;// Ambang sudut permukaan datar (mencegah noda di jalan)
static float g_blurSharpness   = 1.20f; // Ketajaman tepi bilateral blur

// Opsional: Soft Bloom & Color Grading
static bool  g_bloomEnabled    = false;
static float g_bloomIntensity  = 0.28f;
static float g_bloomThreshold  = 0.72f;

static bool  g_colorEnabled    = false;
static float g_vibrance        = 0.25f;
static float g_contrast        = 1.03f;
static float g_warmth          = 0.15f;

// Area pengecualian jendela menu ImGui
static bool  g_ovActive        = false;
static float g_ovX             = 0.0f;
static float g_ovY             = 0.0f;
static float g_ovW             = 0.0f;
static float g_ovH             = 0.0f;

// Statistik Diagnostik Live (seperti pada overlay video)
static uint64_t g_frameCounter = 0;
static NSUInteger g_lastSceneW = 0;
static NSUInteger g_lastSceneH = 0;
static NSUInteger g_lastDepthFmt = 0;
static bool g_depthCaptured    = false;
static char g_debugBuf[256]    = "SSAO Native: Menunggu 3D Scene...";

// 20 float = 80 byte (16-byte aligned untuk Metal)
struct ShaderUniforms {
    float ssaoEnabled;
    float blurEnabled;
    float aoIntensity;
    float aoRadius;

    float aoBias;
    float blurSharpness;
    float bloomEnabled;
    float bloomIntensity;

    float bloomThreshold;
    float colorEnabled;
    float vibrance;
    float contrast;

    float warmth;
    float resX;
    float resY;
    float ovActive;

    float ovX;
    float ovY;
    float ovW;
    float ovH;
};

static id<MTLDevice>              g_mtlDevice     = nil;
static id<MTLRenderPipelineState> g_rawPipeline   = nil;
static id<MTLRenderPipelineState> g_blurPipeline  = nil;
static id<MTLRenderPipelineState> g_compPipeline  = nil;
static MTLPixelFormat             g_compFormat    = MTLPixelFormatInvalid;

static id<MTLTexture>             g_copyColorTex  = nil;
static id<MTLTexture>             g_aoRawTex      = nil;
static id<MTLTexture>             g_aoBlurTex     = nil;
static NSUInteger                 g_texW          = 0;
static NSUInteger                 g_texH          = 0;
static Class                      g_rpdCls        = Nil;

// Pelacak per-frame untuk menangkap Color & Depth 3D Scene sebelum HUD 2D digambar
static __weak id<MTLCommandBuffer> g_trackedCmdBuf   = nil;
static __weak id<MTLTexture>       g_trackedColorTex = nil;
static __weak id<MTLTexture>       g_trackedDepthTex = nil;
static bool                        g_ssaoApplied     = false;

static const char kMetalDepthSSAOCStr[] = R"METAL(
#include <metal_stdlib>
using namespace metal;

struct Uniforms {
    float ssaoEnabled;
    float blurEnabled;
    float aoIntensity;
    float aoRadius;

    float aoBias;
    float blurSharpness;
    float bloomEnabled;
    float bloomIntensity;

    float bloomThreshold;
    float colorEnabled;
    float vibrance;
    float contrast;

    float warmth;
    float resX;
    float resY;
    float ovActive;

    float ovX;
    float ovY;
    float ovW;
    float ovH;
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

inline bool isInImGuiRect(float2 uv, constant Uniforms& u) {
    if (u.ovActive < 0.5f || u.ovW <= 0.005f || u.ovH <= 0.005f) return false;
    return (uv.x >= u.ovX && uv.x <= (u.ovX + u.ovW) &&
            uv.y >= u.ovY && uv.y <= (u.ovY + u.ovH));
}

// Konversi Hardware Depth [0..1] ke jarak linear view-space (meter) untuk RenderWare GTA SA
inline float linearizeDepth(float d) {
    const float zNear = 0.45f;
    const float zFar  = 450.0f;
    float clampedD = clamp(d, 0.00001f, 0.99999f);
    return (zNear * zFar) / (zFar - clampedD * (zFar - zNear));
}

// Rekonstruksi posisi 3D View-Space dari UV dan linear depth
inline float3 reconstructViewPos(float2 uv, float z, float aspect) {
    const float tanHalfFovY = 0.7002075f; // ~70 deg vertical FOV
    float tanHalfFovX = tanHalfFovY * aspect;
    float2 ndc = float2(uv.x * 2.0f - 1.0f, 1.0f - uv.y * 2.0f);
    return float3(ndc.x * tanHalfFovX * z, ndc.y * tanHalfFovY * z, z);
}

inline float ign(float2 p) {
    return fract(52.9829189f * fract(dot(p, float2(0.06711056f, 0.00583715f))));
}

// 16-tap Poisson / Hemisphere Spiral Kernel
constant float2 kSampleKernel[16] = {
    float2(-0.184, -0.112), float2( 0.241, -0.095),
    float2(-0.072,  0.295), float2( 0.145,  0.310),
    float2(-0.420, -0.180), float2( 0.445, -0.210),
    float2(-0.230,  0.460), float2( 0.290,  0.440),
    float2(-0.620,  0.080), float2( 0.640,  0.060),
    float2(-0.460, -0.510), float2( 0.490, -0.480),
    float2(-0.110, -0.740), float2( 0.120,  0.760),
    float2(-0.790, -0.360), float2( 0.810,  0.340)
};

// PASS 1: True 3D Depth-Buffer Ambient Occlusion (Scalable Ambient Obscurance)
fragment half4 fs_ssao_raw(VertexOut in [[stage_in]],
                           depth2d<float> depthTex [[texture(0)]],
                           constant Uniforms& u [[buffer(0)]]) {
    constexpr sampler sPt(coord::normalized, address::clamp_to_edge, filter::nearest);
    float2 uv = in.uv;

    if (u.ssaoEnabled < 0.5f || isInImGuiRect(uv, u)) {
        return half4(1.0h);
    }

    float rawD = depthTex.sample(sPt, uv);
    // Abaikan langit / far plane (depth >= 0.9985)
    if (rawD >= 0.9985f || rawD <= 0.0001f) {
        return half4(1.0h);
    }

    float zC = linearizeDepth(rawD);
    // Redam AO secara halus pada jarak sangat jauh (> 110m) agar horizon tetap bersih
    float distFade = 1.0f - smoothstep(75.0f, 120.0f, zC);
    if (distFade <= 0.001f) {
        return half4(1.0h);
    }

    float aspect = max(u.resX, 1.0f) / max(u.resY, 1.0f);
    float2 texel = float2(1.0f / max(u.resX, 1.0f), 1.0f / max(u.resY, 1.0f));

    float3 P = reconstructViewPos(uv, zC, aspect);

    // Rekonstruksi Normal 3D Tahan-Tepi (Edge-Preserving) agar tidak bocor di siluet objek
    float dL = depthTex.sample(sPt, uv + float2(-texel.x, 0.0f));
    float dR = depthTex.sample(sPt, uv + float2( texel.x, 0.0f));
    float dU = depthTex.sample(sPt, uv + float2(0.0f, -texel.y));
    float dD = depthTex.sample(sPt, uv + float2(0.0f,  texel.y));

    float zL = linearizeDepth(dL);
    float zR = linearizeDepth(dR);
    float zU = linearizeDepth(dU);
    float zD = linearizeDepth(dD);

    float3 dPdx = (abs(zR - zC) < abs(zC - zL))
                ? (reconstructViewPos(uv + float2(texel.x, 0.0f), zR, aspect) - P)
                : (P - reconstructViewPos(uv - float2(texel.x, 0.0f), zL, aspect));

    float3 dPdy = (abs(zD - zC) < abs(zC - zU))
                ? (reconstructViewPos(uv + float2(0.0f, texel.y), zD, aspect) - P)
                : (P - reconstructViewPos(uv - float2(0.0f, texel.y), zU, aspect));

    float3 N = normalize(cross(dPdy, dPdx));

    // Proyeksi radius dunia (meter) ke radius layar (UV) berdasarkan jarak kamera
    const float tanHalfFovY = 0.7002075f;
    float worldRadius = clamp(u.aoRadius, 0.15f, 2.50f);
    float screenRadiusY = (worldRadius / (zC * tanHalfFovY)) * 0.5f;
    // Batasi radius piksel maksimum agar tetap tajam dan cepat
    float maxRadiusY = 48.0f * texel.y;
    screenRadiusY = clamp(screenRadiusY, 2.0f * texel.y, maxRadiusY);
    float2 screenRadius = float2(screenRadiusY / aspect, screenRadiusY);

    float angle = ign(in.position.xy) * 6.2831853f;
    float sA = sin(angle);
    float cA = cos(angle);

    float occlusion = 0.0f;
    float bias = clamp(u.aoBias, 0.005f, 0.25f) + (zC * 0.0008f);

    for (int i = 0; i < 16; i++) {
        float2 k = kSampleKernel[i];
        float2 rotK = float2(k.x * cA - k.y * sA, k.x * sA + k.y * cA);
        float2 sampleUV = clamp(uv + rotK * screenRadius, float2(0.001f), float2(0.999f));

        float sampleD = depthTex.sample(sPt, sampleUV);
        if (sampleD >= 0.9985f) continue;

        float sampleZ = linearizeDepth(sampleD);
        float3 S = reconstructViewPos(sampleUV, sampleZ, aspect);
        float3 v = S - P;
        float dist2 = dot(v, v);
        float dist = sqrt(max(dist2, 0.00001f));

        // Tolak objek latar belakang yang terpisah jauh di belakang (mencegah halo hitam di sekitar karakter)
        if (dist > worldRadius * 1.45f) continue;

        float NdotV = dot(N, v) / dist;
        float falloff = saturate(1.0f - (dist / (worldRadius * 1.45f)));
        falloff = falloff * falloff;

        // Permukaan datar (jalan aspal): NdotV ≈ 0 -> terlindungi oleh bias -> 0 oklusi!
        // Sudut atap, pertemuan dinding-tanah, lipatan jaket: NdotV > bias -> oklusi kuat!
        occlusion += max(0.0f, NdotV - bias) * falloff;
    }

    float rawAO = (occlusion / 16.0f) * u.aoIntensity * 2.35f * distFade;
    float ao = saturate(1.0f - pow(saturate(rawAO), 1.15f));
    return half4(half(ao));
}

// PASS 2: Edge-Aware Bilateral Depth Blur (Menghaluskan noise tanpa bocor keluar objek)
fragment half4 fs_ssao_blur(VertexOut in [[stage_in]],
                            texture2d<float> aoTex [[texture(0)]],
                            depth2d<float> depthTex [[texture(1)]],
                            constant Uniforms& u [[buffer(0)]]) {
    constexpr sampler sPt(coord::normalized, address::clamp_to_edge, filter::nearest);
    float2 uv = in.uv;

    float centerAO = aoTex.sample(sPt, uv).r;
    if (u.ssaoEnabled < 0.5f || u.blurEnabled < 0.5f || isInImGuiRect(uv, u)) {
        return half4(half(centerAO));
    }

    float centerD = depthTex.sample(sPt, uv);
    if (centerD >= 0.9985f) {
        return half4(1.0h);
    }

    float centerZ = linearizeDepth(centerD);
    float2 texel = float2(1.0f / max(u.resX, 1.0f), 1.0f / max(u.resY, 1.0f));
    float depthSensitivity = max(0.5f, u.blurSharpness * 2.5f) / max(centerZ * 0.15f, 0.15f);

    float sumAO = centerAO * 4.0f;
    float sumW  = 4.0f;

    // 5x5 Cross-Bilateral Filter
    for (int y = -2; y <= 2; y++) {
        for (int x = -2; x <= 2; x++) {
            if (x == 0 && y == 0) continue;
            float2 sUV = clamp(uv + float2(float(x), float(y)) * (texel * 1.35f), float2(0.001f), float2(0.999f));
            float sD = depthTex.sample(sPt, sUV);
            if (sD >= 0.9985f) continue;

            float sZ = linearizeDepth(sD);
            float zDiff = abs(sZ - centerZ);
            float spatialW = exp(-float(x * x + y * y) * 0.22f);
            float depthW   = exp(-zDiff * depthSensitivity);
            float w = spatialW * depthW;

            sumAO += aoTex.sample(sPt, sUV).r * w;
            sumW  += w;
        }
    }

    return half4(half(sumAO / max(sumW, 0.001f)));
}

// PASS 3: Composite AO onto 3D Scene (Sebelum 2D HUD digambar)
fragment half4 fs_ssao_composite(VertexOut in [[stage_in]],
                                 texture2d<half> colorTex [[texture(0)]],
                                 texture2d<float> aoTex [[texture(1)]],
                                 constant Uniforms& u [[buffer(0)]]) {
    constexpr sampler sLin(coord::normalized, address::clamp_to_edge, filter::linear);
    float2 uv = in.uv;
    half4 base = colorTex.sample(sLin, uv);

    if (isInImGuiRect(uv, u)) {
        return base;
    }

    half3 col = base.rgb;

    // 1. Terapkan Hardware Depth SSAO
    if (u.ssaoEnabled > 0.5f) {
        half ao = half(aoTex.sample(sLin, uv).r);
        // Nuansa bayangan ambient natural (sedikit sejuk di area teduh)
        half3 shadowTint = mix(half3(0.92h, 0.94h, 0.99h), half3(1.0h), ao);
        col *= (ao * shadowTint);
    }

    // 2. Opsional: Soft HDR Bloom
    if (u.bloomEnabled > 0.5f && u.bloomIntensity > 0.01f) {
        float2 texel = float2(1.0f / max(u.resX, 1.0f), 1.0f / max(u.resY, 1.0f)) * 3.5f;
        half3 b0 = colorTex.sample(sLin, uv + float2(-texel.x, -texel.y)).rgb;
        half3 b1 = colorTex.sample(sLin, uv + float2( texel.x, -texel.y)).rgb;
        half3 b2 = colorTex.sample(sLin, uv + float2(-texel.x,  texel.y)).rgb;
        half3 b3 = colorTex.sample(sLin, uv + float2( texel.x,  texel.y)).rgb;
        half3 avg = 0.25h * (b0 + b1 + b2 + b3);
        half lum = dot(avg, half3(0.2126h, 0.7152h, 0.0722h));
        half knee = smoothstep(half(u.bloomThreshold), 0.98h, lum);
        half3 headroom = saturate(1.0h - col);
        col += avg * (knee * knee) * half(u.bloomIntensity * 0.65f) * headroom;
    }

    // 3. Opsional: Filmic Color Grading
    if (u.colorEnabled > 0.5f) {
        half lum = dot(col, half3(0.2126h, 0.7152h, 0.0722h));
        half sat = max(col.r, max(col.g, col.b)) - min(col.r, min(col.g, col.b));
        half vib = 1.0h + half(u.vibrance) * (1.0h - sat) * 0.85h;
        col = mix(half3(lum), col, clamp(vib, 0.5h, 1.45h));

        half warm = half(u.warmth);
        col.r *= (1.0h + warm * 0.06h);
        col.g *= (1.0h + warm * 0.02h);
        col.b *= (1.0h - warm * 0.03h);

        col = saturate((col - 0.5h) * half(u.contrast) + 0.5h);
    }

    return half4(col, base.a);
}
)METAL";

static bool IsDepthPixelFormat(MTLPixelFormat fmt) {
    switch (fmt) {
        case MTLPixelFormatDepth16Unorm:
        case MTLPixelFormatDepth32Float:
        case MTLPixelFormatDepth24Unorm_Stencil8:
        case MTLPixelFormatDepth32Float_Stencil8:
            return true;
        default:
            return false;
    }
}

static bool SetupDepthSSAOPipelines(id<MTLDevice> device, MTLPixelFormat colorFmt, NSUInteger w, NSUInteger h) {
    if (!device || colorFmt == MTLPixelFormatInvalid || w < 16 || h < 16) return false;

    if (!g_rawPipeline || !g_blurPipeline || !g_compPipeline || g_compFormat != colorFmt) {
        NSError *err = nil;
        NSString *src = [NSString stringWithUTF8String:kMetalDepthSSAOCStr];
        id<MTLLibrary> lib = [device newLibraryWithSource:src options:nil error:&err];
        if (!lib) return false;

        id<MTLFunction> vs     = [lib newFunctionWithName:@"vs_main"];
        id<MTLFunction> fsRaw  = [lib newFunctionWithName:@"fs_ssao_raw"];
        id<MTLFunction> fsBlur = [lib newFunctionWithName:@"fs_ssao_blur"];
        id<MTLFunction> fsComp = [lib newFunctionWithName:@"fs_ssao_composite"];
        if (!vs || !fsRaw || !fsBlur || !fsComp) return false;

        Class descCls = objc_getClass("MTLRenderPipelineDescriptor");
        if (!descCls) return false;

        MTLRenderPipelineDescriptor *rawDesc = [[descCls alloc] init];
        rawDesc.vertexFunction = vs;
        rawDesc.fragmentFunction = fsRaw;
        rawDesc.colorAttachments[0].pixelFormat = MTLPixelFormatR8Unorm;
        g_rawPipeline = [device newRenderPipelineStateWithDescriptor:rawDesc error:&err];

        MTLRenderPipelineDescriptor *blurDesc = [[descCls alloc] init];
        blurDesc.vertexFunction = vs;
        blurDesc.fragmentFunction = fsBlur;
        blurDesc.colorAttachments[0].pixelFormat = MTLPixelFormatR8Unorm;
        g_blurPipeline = [device newRenderPipelineStateWithDescriptor:blurDesc error:&err];

        MTLRenderPipelineDescriptor *compDesc = [[descCls alloc] init];
        compDesc.vertexFunction = vs;
        compDesc.fragmentFunction = fsComp;
        compDesc.colorAttachments[0].pixelFormat = colorFmt;
        g_compPipeline = [device newRenderPipelineStateWithDescriptor:compDesc error:&err];

        if (!g_rawPipeline || !g_blurPipeline || !g_compPipeline) return false;
        g_compFormat = colorFmt;
        g_rpdCls = objc_getClass("MTLRenderPassDescriptor");
    }

    if (!g_copyColorTex || !g_aoRawTex || !g_aoBlurTex || g_texW != w || g_texH != h) {
        Class tdCls = objc_getClass("MTLTextureDescriptor");
        if (!tdCls) return false;

        MTLTextureDescriptor *cTd = [tdCls texture2DDescriptorWithPixelFormat:colorFmt width:w height:h mipmapped:NO];
        cTd.usage = MTLTextureUsageShaderRead;
        cTd.storageMode = MTLStorageModePrivate;
        g_copyColorTex = [device newTextureWithDescriptor:cTd];

        MTLTextureDescriptor *aoTd = [tdCls texture2DDescriptorWithPixelFormat:MTLPixelFormatR8Unorm width:w height:h mipmapped:NO];
        aoTd.usage = MTLTextureUsageShaderRead | MTLTextureUsageRenderTarget;
        aoTd.storageMode = MTLStorageModePrivate;
        g_aoRawTex  = [device newTextureWithDescriptor:aoTd];
        g_aoBlurTex = [device newTextureWithDescriptor:aoTd];

        g_texW = w;
        g_texH = h;
    }
    return true;
}

static void ExecuteDepthSSAO(id<MTLCommandBuffer> cmdBuf, id<MTLTexture> sceneColorTex, id<MTLTexture> sceneDepthTex) {
    if (!cmdBuf || !sceneColorTex || !sceneDepthTex) return;
    if (!g_ssaoEnabled && !g_bloomEnabled && !g_colorEnabled) return;

    // Pastikan tekstur depth mendukung ShaderRead dan bukan Memoryless
    if (sceneDepthTex.storageMode == MTLStorageModeMemoryless) return;
    if (!(sceneDepthTex.usage & MTLTextureUsageShaderRead)) return;
    if (!(sceneColorTex.usage & MTLTextureUsageRenderTarget)) return;

    NSUInteger w = sceneColorTex.width;
    NSUInteger h = sceneColorTex.height;
    if (sceneDepthTex.width != w || sceneDepthTex.height != h) return;

    @autoreleasepool {
        if (!SetupDepthSSAOPipelines(cmdBuf.device, sceneColorTex.pixelFormat, w, h) || !g_rpdCls) return;

        // Salin warna 3D scene saat ini ke g_copyColorTex sebelum ditimpa komposit AO
        id<MTLBlitCommandEncoder> blit = [cmdBuf blitCommandEncoder];
        [blit copyFromTexture:sceneColorTex sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0,0,0)
                   sourceSize:MTLSizeMake(w,h,1) toTexture:g_copyColorTex destinationSlice:0 destinationLevel:0 destinationOrigin:MTLOriginMake(0,0,0)];
        [blit endEncoding];

        ShaderUniforms u = {
            g_ssaoEnabled ? 1.0f : 0.0f,
            g_blurEnabled ? 1.0f : 0.0f,
            g_aoIntensity,
            g_aoRadius,

            g_aoBias,
            g_blurSharpness,
            g_bloomEnabled ? 1.0f : 0.0f,
            g_bloomIntensity,

            g_bloomThreshold,
            g_colorEnabled ? 1.0f : 0.0f,
            g_vibrance,
            g_contrast,

            g_warmth,
            (float)w,
            (float)h,
            g_ovActive ? 1.0f : 0.0f,

            g_ovX,
            g_ovY,
            g_ovW,
            g_ovH
        };

        id<MTLTexture> finalAOTex = g_aoRawTex;

        if (g_ssaoEnabled) {
            // Pass 1: Hitung SSAO dari Hardware Depth Buffer 3D
            MTLRenderPassDescriptor *rawRPD = [g_rpdCls renderPassDescriptor];
            rawRPD.colorAttachments[0].texture = g_aoRawTex;
            rawRPD.colorAttachments[0].loadAction = MTLLoadActionDontCare;
            rawRPD.colorAttachments[0].storeAction = MTLStoreActionStore;
            id<MTLRenderCommandEncoder> rawEnc = [cmdBuf renderCommandEncoderWithDescriptor:rawRPD];
            [rawEnc setRenderPipelineState:g_rawPipeline];
            [rawEnc setFragmentTexture:sceneDepthTex atIndex:0];
            [rawEnc setFragmentBytes:&u length:sizeof(u) atIndex:0];
            [rawEnc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
            [rawEnc endEncoding];

            // Pass 2: Bilateral Depth Blur
            if (g_blurEnabled) {
                MTLRenderPassDescriptor *blurRPD = [g_rpdCls renderPassDescriptor];
                blurRPD.colorAttachments[0].texture = g_aoBlurTex;
                blurRPD.colorAttachments[0].loadAction = MTLLoadActionDontCare;
                blurRPD.colorAttachments[0].storeAction = MTLStoreActionStore;
                id<MTLRenderCommandEncoder> blurEnc = [cmdBuf renderCommandEncoderWithDescriptor:blurRPD];
                [blurEnc setRenderPipelineState:g_blurPipeline];
                [blurEnc setFragmentTexture:g_aoRawTex atIndex:0];
                [blurEnc setFragmentTexture:sceneDepthTex atIndex:1];
                [blurEnc setFragmentBytes:&u length:sizeof(u) atIndex:0];
                [blurEnc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
                [blurEnc endEncoding];
                finalAOTex = g_aoBlurTex;
            }
        }

        // Pass 3: Gabungkan SSAO ke Scene Color (sebelum 2D HUD digambar)
        MTLRenderPassDescriptor *compRPD = [g_rpdCls renderPassDescriptor];
        compRPD.colorAttachments[0].texture = sceneColorTex;
        compRPD.colorAttachments[0].loadAction = MTLLoadActionDontCare;
        compRPD.colorAttachments[0].storeAction = MTLStoreActionStore;
        id<MTLRenderCommandEncoder> compEnc = [cmdBuf renderCommandEncoderWithDescriptor:compRPD];
        [compEnc setRenderPipelineState:g_compPipeline];
        [compEnc setFragmentTexture:g_copyColorTex atIndex:0];
        [compEnc setFragmentTexture:finalAOTex atIndex:1];
        [compEnc setFragmentBytes:&u length:sizeof(u) atIndex:0];
        [compEnc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        [compEnc endEncoding];
    }
}

// Hook 1: Paksa tekstur Depth & Scene RenderTarget memakai StorageModePrivate + ShaderRead
static IMP orig_newTextureWithDescriptor = NULL;
static id<MTLTexture> hooked_newTextureWithDescriptor(id self, SEL _cmd, MTLTextureDescriptor *desc) {
    if (desc) {
        if (IsDepthPixelFormat(desc.pixelFormat)) {
            if (desc.storageMode == MTLStorageModeMemoryless) {
                desc.storageMode = MTLStorageModePrivate;
            }
            desc.usage |= MTLTextureUsageShaderRead;
        } else if ((desc.usage & MTLTextureUsageRenderTarget) && desc.width >= 640 && desc.height >= 360) {
            if (desc.storageMode == MTLStorageModeMemoryless) {
                desc.storageMode = MTLStorageModePrivate;
            }
            desc.usage |= MTLTextureUsageShaderRead;
        }
    }
    return ((id<MTLTexture> (*)(id, SEL, MTLTextureDescriptor *))orig_newTextureWithDescriptor)(self, _cmd, desc);
}

// Hook 2: Cegah game membuang Depth Buffer & jalankan SSAO tepat sebelum 2D HUD Pass
static IMP orig_renderCommandEncoderWithDescriptor = NULL;
static id<MTLRenderCommandEncoder> hooked_renderCommandEncoderWithDescriptor(id self, SEL _cmd, MTLRenderPassDescriptor *rpd) {
    id<MTLCommandBuffer> cmdBuf = (id<MTLCommandBuffer>)self;
    if (rpd) {
        id<MTLTexture> depthTex = rpd.depthAttachment.texture;
        id<MTLTexture> colorTex = rpd.colorAttachments[0].resolveTexture ? rpd.colorAttachments[0].resolveTexture : rpd.colorAttachments[0].texture;

        if (depthTex && colorTex && colorTex.width >= 800 && colorTex.height >= 400 &&
            depthTex.width == colorTex.width && depthTex.height == colorTex.height) {
            // Ini adalah 3D Scene Pass utama: cegah game membuang depth buffer!
            if (depthTex.storageMode != MTLStorageModeMemoryless) {
                rpd.depthAttachment.storeAction = MTLStoreActionStore;
            }
            if (rpd.colorAttachments[0].resolveTexture) {
                rpd.colorAttachments[0].storeAction = MTLStoreActionStoreAndMultisampleResolve;
            } else {
                rpd.colorAttachments[0].storeAction = MTLStoreActionStore;
            }

            g_trackedCmdBuf   = cmdBuf;
            g_trackedColorTex = colorTex;
            g_trackedDepthTex = depthTex;
            g_ssaoApplied     = false;

            g_lastSceneW   = colorTex.width;
            g_lastSceneH   = colorTex.height;
            g_lastDepthFmt = (NSUInteger)depthTex.pixelFormat;
            g_depthCaptured = (depthTex.storageMode != MTLStorageModeMemoryless) && ((depthTex.usage & MTLTextureUsageShaderRead) != 0);
        } else {
            // Pass berikutnya tanpa depth (2D HUD / Radar / Tombol): jalankan SSAO dulu sebelum HUD digambar!
            id<MTLCommandBuffer> trackedCB = g_trackedCmdBuf;
            id<MTLTexture> cTex = g_trackedColorTex;
            id<MTLTexture> dTex = g_trackedDepthTex;
            if (trackedCB == cmdBuf && !g_ssaoApplied && cTex && dTex) {
                ExecuteDepthSSAO(cmdBuf, cTex, dTex);
                g_ssaoApplied = true;
            }
        }
    }
    return ((id<MTLRenderCommandEncoder> (*)(id, SEL, MTLRenderPassDescriptor *))orig_renderCommandEncoderWithDescriptor)(self, _cmd, rpd);
}

// Hook 3: Fallback jika 2D HUD tidak memakai encoder terpisah
static IMP orig_presentDrawable = NULL;
static void hooked_presentDrawable(id self, SEL _cmd, id<MTLDrawable> drawable) {
    id<MTLCommandBuffer> cmdBuf = (id<MTLCommandBuffer>)self;
    id<MTLCommandBuffer> trackedCB = g_trackedCmdBuf;
    id<MTLTexture> cTex = g_trackedColorTex;
    id<MTLTexture> dTex = g_trackedDepthTex;

    if (trackedCB == cmdBuf && !g_ssaoApplied && cTex && dTex) {
        ExecuteDepthSSAO(cmdBuf, cTex, dTex);
        g_ssaoApplied = true;
    }

    g_frameCounter++;
    g_trackedCmdBuf = nil;

    if (orig_presentDrawable) {
        ((void (*)(id, SEL, id<MTLDrawable>))orig_presentDrawable)(self, _cmd, drawable);
    }
}

extern "C" {
    __attribute__((visibility("default"))) void SetSSAOEnabled(bool enabled)    { g_ssaoEnabled = enabled; }
    __attribute__((visibility("default"))) void SetBlurEnabled(bool enabled)    { g_blurEnabled = enabled; }
    __attribute__((visibility("default"))) void SetAOIntensity(float v)         { g_aoIntensity = v; }
    __attribute__((visibility("default"))) void SetAORadius(float v)            { g_aoRadius = v; }
    __attribute__((visibility("default"))) void SetAOBias(float v)              { g_aoBias = v; }
    __attribute__((visibility("default"))) void SetBlurSharpness(float v)       { g_blurSharpness = v; }

    __attribute__((visibility("default"))) void SetBloomEnabled(bool enabled)   { g_bloomEnabled = enabled; }
    __attribute__((visibility("default"))) void SetBloomIntensity(float v)      { g_bloomIntensity = v; }
    __attribute__((visibility("default"))) void SetBloomThreshold(float v)      { g_bloomThreshold = v; }

    __attribute__((visibility("default"))) void SetColorEnabled(bool enabled)   { g_colorEnabled = enabled; }
    __attribute__((visibility("default"))) void SetVibrance(float v)            { g_vibrance = v; }
    __attribute__((visibility("default"))) void SetContrast(float v)            { g_contrast = v; }
    __attribute__((visibility("default"))) void SetWarmth(float v)              { g_warmth = v; }

    __attribute__((visibility("default"))) void SetOverlayRect(bool a, float x, float y, float w, float h) {
        g_ovActive = a; g_ovX = x; g_ovY = y; g_ovW = w; g_ovH = h;
    }

    __attribute__((visibility("default"))) const char* GetSSAODebugInfo(void) {
        snprintf(g_debugBuf, sizeof(g_debugBuf),
                 "SSAO Native | frame: %llu\n%s depth=%lu, scene %lux%lu\nCegah game membuang depth: %s",
                 (unsigned long long)g_frameCounter,
                 g_depthCaptured ? "AKTIF" : "MENUNGGU",
                 (unsigned long)g_lastDepthFmt,
                 (unsigned long)g_lastSceneW,
                 (unsigned long)g_lastSceneH,
                 g_depthCaptured ? "OK" : "OFF");
        return g_debugBuf;
    }
}

__attribute__((constructor))
static void InitDepthSSAOHooks() {
    @autoreleasepool {
        dlopen("/System/Library/Frameworks/Metal.framework/Metal", RTLD_NOW);
        dlopen("/System/Library/Frameworks/QuartzCore.framework/QuartzCore", RTLD_NOW);

        typedef id<MTLDevice> (*PFN_MTLCreateSystemDefaultDevice)(void);
        PFN_MTLCreateSystemDefaultDevice fnDev = (PFN_MTLCreateSystemDefaultDevice)dlsym(RTLD_DEFAULT, "MTLCreateSystemDefaultDevice");
        if (fnDev) {
            g_mtlDevice = fnDev();
            if (g_mtlDevice) {
                Class devCls = [g_mtlDevice class];
                if (devCls) {
                    Method mTex = class_getInstanceMethod(devCls, @selector(newTextureWithDescriptor:));
                    if (mTex) {
                        orig_newTextureWithDescriptor = method_getImplementation(mTex);
                        method_setImplementation(mTex, (IMP)hooked_newTextureWithDescriptor);
                    }
                }

                id<MTLCommandQueue> q = [g_mtlDevice newCommandQueue];
                id<MTLCommandBuffer> cb = [q commandBuffer];
                Class cbCls = [cb class];
                if (cbCls) {
                    Method mEnc = class_getInstanceMethod(cbCls, @selector(renderCommandEncoderWithDescriptor:));
                    if (mEnc) {
                        orig_renderCommandEncoderWithDescriptor = method_getImplementation(mEnc);
                        method_setImplementation(mEnc, (IMP)hooked_renderCommandEncoderWithDescriptor);
                    }

                    Method mPres = class_getInstanceMethod(cbCls, @selector(presentDrawable:));
                    if (mPres) {
                        orig_presentDrawable = method_getImplementation(mPres);
                        method_setImplementation(mPres, (IMP)hooked_presentDrawable);
                    }
                }
            }
        }
    }
}
