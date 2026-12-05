#import <Foundation/Foundation.h>
#import <UIKit/UIKit.h>
#import <Metal/Metal.h>
#import <QuartzCore/QuartzCore.h>
#import <OpenGLES/EAGL.h>
#import <OpenGLES/ES3/gl.h>
#import <objc/runtime.h>
#include <dlfcn.h>
#include <stdio.h>

// Parameter Efek (Default OFF saat login, diaktifkan via /ssao)
static bool g_shaderEnabled = false;
static float g_aoIntensity = 1.45f;
static float g_aoRadius = 0.85f;
static float g_fxaaIntensity = 1.0f;
static float g_bloomIntensity = 0.35f;
static float g_gradingIntensity = 0.75f;

// Diagnostik
static volatile int g_metalFrames = 0;
static volatile int g_eaglFrames = 0;
static volatile int g_drawnFrames = 0;
static int g_lastW = 0;
static int g_lastH = 0;
static char g_statusStr[64] = "Siap";
static char g_debugBuffer[512] = "";

// --- METAL PIPELINE STATE (32-Byte Aligned Uniforms) ---
struct ShaderUniforms {
    float aoIntensity;
    float aoRadius;
    float bloomIntensity;
    float gradingIntensity;
    float fxaaIntensity;
    float resX;
    float resY;
    float pad0;
};

static id<MTLDevice> g_mtlDevice = nil;
static id<MTLRenderPipelineState> g_aoPipeline = nil;
static id<MTLRenderPipelineState> g_compPipeline = nil;
static MTLPixelFormat g_mtlFormat = MTLPixelFormatInvalid;
static id<MTLTexture> g_mtlCopyTex = nil;
static id<MTLTexture> g_mtlAOTex = nil;
static NSUInteger g_mtlW = 0;
static NSUInteger g_mtlH = 0;

static NSString* const kMetalShaderSource =
    @"#include <metal_stdlib>\n"
    @"using namespace metal;\n"
    @"struct Uniforms {\n"
    @"    float aoIntensity;\n"
    @"    float aoRadius;\n"
    @"    float bloomIntensity;\n"
    @"    float gradingIntensity;\n"
    @"    float fxaaIntensity;\n"
    @"    float resX;\n"
    @"    float resY;\n"
    @"    float pad0;\n"
    @"};\n"
    @"struct VertexOut {\n"
    @"    float4 position [[position]];\n"
    @"    float2 uv;\n"
    @"};\n"
    @"vertex VertexOut vs_main(uint vid [[vertex_id]]) {\n"
    @"    float2 pos[3] = { float2(-1.0, -1.0), float2(3.0, -1.0), float2(-1.0, 3.0) };\n"
    @"    float2 uv[3]  = { float2(0.0, 1.0),  float2(2.0, 1.0),  float2(0.0, -1.0) };\n"
    @"    VertexOut out;\n"
    @"    out.position = float4(pos[vid], 0.0, 1.0);\n"
    @"    out.uv = uv[vid];\n"
    @"    return out;\n"
    @"}\n"
    @"inline float getLuma(float3 c) { return dot(c, float3(0.299, 0.587, 0.114)); }\n"
    @"inline float ignNoise(float2 pos) {\n"
    @"    return fract(52.9829189 * fract(dot(pos, float2(0.06711056, 0.00583715))));\n"
    @"}\n"
    // --- PASS 1: RESHADE-STYLE ROTATED POISSON AMBIENT OCCLUSION ---
    @"fragment float4 fs_ao_pass(VertexOut in [[stage_in]],\n"
    @"                           texture2d<float> colorTex [[texture(0)]],\n"
    @"                           constant Uniforms& u [[buffer(0)]]) {\n"
    @"    constexpr sampler s(mag_filter::linear, min_filter::linear, address::clamp_to_edge);\n"
    @"    float2 uv = in.uv;\n"
    @"    float3 col = colorTex.sample(s, uv).rgb;\n"
    @"    float centerLuma = getLuma(col);\n"
    @"    float2 texel = float2(1.0 / max(u.resX, 1.0), 1.0 / max(u.resY, 1.0));\n"
    @"    float nL = getLuma(colorTex.sample(s, uv + float2(-texel.x, 0.0)).rgb);\n"
    @"    float nR = getLuma(colorTex.sample(s, uv + float2( texel.x, 0.0)).rgb);\n"
    @"    float nD = getLuma(colorTex.sample(s, uv + float2(0.0, -texel.y)).rgb);\n"
    @"    float nU = getLuma(colorTex.sample(s, uv + float2(0.0,  texel.y)).rgb);\n"
    @"    float sharpEdge = max(max(abs(nL - centerLuma), abs(nR - centerLuma)), max(abs(nD - centerLuma), abs(nU - centerLuma)));\n"
    @"    float isHUD = (sharpEdge > 0.50) ? 1.0 : 0.0;\n"
    @"    bool isSky = (centerLuma > 0.64 && uv.y < 0.44);\n"
    @"    if (isHUD > 0.5 || isSky || u.aoIntensity <= 0.01) {\n"
    @"        return float4(0.0, centerLuma, isHUD, 1.0);\n"
    @"    }\n"
    @"    float2 poisson[16] = {\n"
    @"        float2(-0.326, -0.406), float2(-0.840, -0.074),\n"
    @"        float2(-0.696,  0.457), float2(-0.203,  0.621),\n"
    @"        float2( 0.962, -0.195), float2( 0.473, -0.480),\n"
    @"        float2( 0.519,  0.767), float2( 0.185, -0.893),\n"
    @"        float2( 0.507,  0.064), float2( 0.896,  0.412),\n"
    @"        float2(-0.322, -0.933), float2(-0.792, -0.598),\n"
    @"        float2(-0.140,  0.170), float2( 0.200, -0.130),\n"
    @"        float2(-0.220, -0.180), float2( 0.160,  0.210)\n"
    @"    };\n"
    @"    float angle = ignNoise(in.position.xy) * 6.2831853;\n"
    @"    float ca = cos(angle);\n"
    @"    float sa = sin(angle);\n"
    @"    float microAO = 0.0;\n"
    @"    float macroAO = 0.0;\n"
    @"    float baseRadius = max(5.0, u.aoRadius * 28.0);\n"
    @"    float normFactor = 1.0 / max(centerLuma + 0.15, 0.22);\n"
    @"    for (int i = 0; i < 16; i++) {\n"
    @"        float2 p = poisson[i];\n"
    @"        float2 rotP = float2(p.x * ca - p.y * sa, p.x * sa + p.y * ca);\n"
    @"        float scale = (i >= 12) ? (baseRadius * 0.26) : baseRadius;\n"
    @"        float2 sampleUV = clamp(uv + rotP * texel * scale, float2(0.002), float2(0.998));\n"
    @"        float sampleLuma = getLuma(colorTex.sample(s, sampleUV).rgb);\n"
    @"        float diff = (sampleLuma - centerLuma) * normFactor;\n"
    @"        if (diff > 0.015) {\n"
    @"            float w = smoothstep(0.015, 0.45, diff) * (1.0 - smoothstep(0.55, 1.35, diff));\n"
    @"            if (i >= 12) microAO += w;\n"
    @"            else macroAO += w;\n"
    @"        }\n"
    @"    }\n"
    @"    float totalAO = ((microAO / 4.0) * 0.42 + (macroAO / 12.0) * 0.88) * u.aoIntensity * 1.30;\n"
    @"    float horizonFade = smoothstep(0.12, 0.56, uv.y);\n"
    @"    float occlusion = clamp(totalAO * mix(0.45, 1.0, horizonFade), 0.0, 0.80);\n"
    @"    return float4(occlusion, centerLuma, isHUD, 1.0);\n"
    @"}\n"
    // --- PASS 2: FXAA + BILATERAL AO DENOISE + BLOOM + COLOR GRADING ---
    @"fragment float4 fs_composite_pass(VertexOut in [[stage_in]],\n"
    @"                                  texture2d<float> colorTex [[texture(0)]],\n"
    @"                                  texture2d<float> aoTex [[texture(1)]],\n"
    @"                                  constant Uniforms& u [[buffer(0)]]) {\n"
    @"    constexpr sampler s(mag_filter::linear, min_filter::linear, address::clamp_to_edge);\n"
    @"    float2 uv = in.uv;\n"
    @"    float2 texel = float2(1.0 / max(u.resX, 1.0), 1.0 / max(u.resY, 1.0));\n"
    @"    float4 base = colorTex.sample(s, uv);\n"
    @"    float3 col = base.rgb;\n"
    @"    float4 aoCenterData = aoTex.sample(s, uv);\n"
    @"    bool isHUD = (aoCenterData.b > 0.35);\n"
    // 1. FXAA (Anti-Aliasing pada garis objek 3D tanpa memburamkan teks HUD)
    @"    if (!isHUD && u.fxaaIntensity > 0.01) {\n"
    @"        float3 rgbNW = colorTex.sample(s, uv + float2(-texel.x, -texel.y)).rgb;\n"
    @"        float3 rgbNE = colorTex.sample(s, uv + float2( texel.x, -texel.y)).rgb;\n"
    @"        float3 rgbSW = colorTex.sample(s, uv + float2(-texel.x,  texel.y)).rgb;\n"
    @"        float3 rgbSE = colorTex.sample(s, uv + float2( texel.x,  texel.y)).rgb;\n"
    @"        float lumaNW = getLuma(rgbNW);\n"
    @"        float lumaNE = getLuma(rgbNE);\n"
    @"        float lumaSW = getLuma(rgbSW);\n"
    @"        float lumaSE = getLuma(rgbSE);\n"
    @"        float lumaM  = getLuma(col);\n"
    @"        float lumaMin = min(lumaM, min(min(lumaNW, lumaNE), min(lumaSW, lumaSE)));\n"
    @"        float lumaMax = max(lumaM, max(max(lumaNW, lumaNE), max(lumaSW, lumaSE)));\n"
    @"        float lumaRange = lumaMax - lumaMin;\n"
    @"        if (lumaRange > max(0.04, lumaMax * 0.12) && lumaRange < 0.65) {\n"
    @"            float2 dir;\n"
    @"            dir.x = -((lumaNW + lumaNE) - (lumaSW + lumaSE));\n"
    @"            dir.y =  ((lumaNW + lumaSW) - (lumaNE + lumaSE));\n"
    @"            float dirReduce = max((lumaNW + lumaNE + lumaSW + lumaSE) * 0.03125, 0.0078125);\n"
    @"            float rcpDirMin = 1.0 / (min(abs(dir.x), abs(dir.y)) + dirReduce);\n"
    @"            dir = clamp(dir * rcpDirMin, float2(-6.0), float2(6.0)) * texel;\n"
    @"            float3 rgbA = 0.5 * (\n"
    @"                colorTex.sample(s, clamp(uv + dir * (1.0 / 3.0 - 0.5), float2(0.001), float2(0.999))).rgb +\n"
    @"                colorTex.sample(s, clamp(uv + dir * (2.0 / 3.0 - 0.5), float2(0.001), float2(0.999))).rgb);\n"
    @"            float3 rgbB = rgbA * 0.5 + 0.25 * (\n"
    @"                colorTex.sample(s, clamp(uv + dir * -0.5, float2(0.001), float2(0.999))).rgb +\n"
    @"                colorTex.sample(s, clamp(uv + dir *  0.5, float2(0.001), float2(0.999))).rgb);\n"
    @"            float lumaB = getLuma(rgbB);\n"
    @"            float3 fxaaCol = ((lumaB < lumaMin) || (lumaB > lumaMax)) ? rgbA : rgbB;\n"
    @"            col = mix(col, fxaaCol, clamp(u.fxaaIntensity, 0.0, 1.0));\n"
    @"        }\n"
    @"    }\n"
    // 2. EDGE-PRESERVING BILATERAL BLUR UNTUK AMBIENT SHADOW MULUS (RESHADE MXAO STYLE)
    @"    if (!isHUD && u.aoIntensity > 0.01) {\n"
    @"        float centerLuma = aoCenterData.g;\n"
    @"        float2 aoTexel = texel * 2.0;\n"
    @"        float aoSum = 0.0;\n"
    @"        float weightSum = 0.0;\n"
    @"        for (int y = -2; y <= 2; y++) {\n"
    @"            for (int x = -2; x <= 2; x++) {\n"
    @"                float2 offset = float2(float(x), float(y)) * aoTexel;\n"
    @"                float4 sData = aoTex.sample(s, clamp(uv + offset, float2(0.002), float2(0.998)));\n"
    @"                float spatialW = exp(-float(x * x + y * y) * 0.22);\n"
    @"                float lumaDiff = abs(sData.g - centerLuma);\n"
    @"                float edgeW = exp(-lumaDiff * 22.0);\n"
    @"                float w = spatialW * edgeW;\n"
    @"                aoSum += sData.r * w;\n"
    @"                weightSum += w;\n"
    @"            }\n"
    @"        }\n"
    @"        float smoothAO = (weightSum > 0.0001) ? (aoSum / weightSum) : aoCenterData.r;\n"
    @"        col *= (1.0 - smoothAO);\n"
    @"        col = mix(col, col * float3(0.93, 0.96, 1.04), smoothAO * 0.42);\n"
    @"    }\n"
    // 3. SOFT BLOOM
    @"    if (!isHUD && u.bloomIntensity > 0.01) {\n"
    @"        float2 dirs[8] = {\n"
    @"            float2(-1.0, 0.0), float2(1.0, 0.0), float2(0.0, -1.0), float2(0.0, 1.0),\n"
    @"            float2(-0.707, -0.707), float2(0.707, -0.707), float2(-0.707, 0.707), float2(0.707, 0.707)\n"
    @"        };\n"
    @"        float3 bloomSum = float3(0.0);\n"
    @"        for (int i = 0; i < 8; i++) {\n"
    @"            float3 s1 = colorTex.sample(s, clamp(uv + dirs[i] * texel * 6.0, float2(0.002), float2(0.998))).rgb;\n"
    @"            float3 s2 = colorTex.sample(s, clamp(uv + dirs[i] * texel * 16.0, float2(0.002), float2(0.998))).rgb;\n"
    @"            float b1 = smoothstep(0.56, 0.95, getLuma(s1));\n"
    @"            float b2 = smoothstep(0.56, 0.95, getLuma(s2));\n"
    @"            bloomSum += s1 * b1 * 0.6 + s2 * b2 * 0.4;\n"
    @"        }\n"
    @"        bloomSum /= 8.0;\n"
    @"        col += bloomSum * u.bloomIntensity * 0.52;\n"
    @"    }\n"
    // 4. FILMIC COLOR GRADING
    @"    if (!isHUD && u.gradingIntensity > 0.01) {\n"
    @"        float g = clamp(u.gradingIntensity, 0.0, 2.0);\n"
    @"        float3 contrasted = clamp((col - 0.5) * (1.0 + 0.16 * g) + 0.5, 0.0, 1.0);\n"
    @"        float maxC = max(contrasted.r, max(contrasted.g, contrasted.b));\n"
    @"        float minC = min(contrasted.r, min(contrasted.g, contrasted.b));\n"
    @"        float sat = maxC - minC;\n"
    @"        float luma = getLuma(contrasted);\n"
    @"        float vib = (1.0 - sat) * 0.36 * g;\n"
    @"        float3 graded = mix(float3(luma), contrasted, 1.0 + vib);\n"
    @"        float3 shadows = float3(0.96, 0.99, 1.04);\n"
    @"        float3 highlights = float3(1.04, 1.01, 0.95);\n"
    @"        graded *= mix(shadows, highlights, smoothstep(0.2, 0.8, luma));\n"
    @"        col = mix(col, clamp(graded, 0.0, 1.0), min(g, 1.0));\n"
    @"    }\n"
    @"    return float4(clamp(col, 0.0, 1.0), base.a);\n"
    @"}\n";

static bool SetupMetalPipelines(id<MTLDevice> device, MTLPixelFormat format, NSUInteger w, NSUInteger h) {
    if (!device || format == MTLPixelFormatInvalid || w < 4 || h < 4) return false;

    if (!g_aoPipeline || !g_compPipeline || g_mtlFormat != format) {
        NSError *err = nil;
        id<MTLLibrary> lib = [device newLibraryWithSource:kMetalShaderSource options:nil error:&err];
        if (!lib) {
            snprintf(g_statusStr, sizeof(g_statusStr), "MSL Err");
            return false;
        }
        id<MTLFunction> vs = [lib newFunctionWithName:@"vs_main"];
        id<MTLFunction> fsAO = [lib newFunctionWithName:@"fs_ao_pass"];
        id<MTLFunction> fsComp = [lib newFunctionWithName:@"fs_composite_pass"];
        if (!vs || !fsAO || !fsComp) return false;

        Class descCls = objc_getClass("MTLRenderPipelineDescriptor");
        if (!descCls) return false;

        MTLRenderPipelineDescriptor *aoDesc = (MTLRenderPipelineDescriptor *)[[descCls alloc] init];
        aoDesc.vertexFunction = vs;
        aoDesc.fragmentFunction = fsAO;
        aoDesc.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
        g_aoPipeline = [device newRenderPipelineStateWithDescriptor:aoDesc error:&err];

        MTLRenderPipelineDescriptor *compDesc = (MTLRenderPipelineDescriptor *)[[descCls alloc] init];
        compDesc.vertexFunction = vs;
        compDesc.fragmentFunction = fsComp;
        compDesc.colorAttachments[0].pixelFormat = format;
        g_compPipeline = [device newRenderPipelineStateWithDescriptor:compDesc error:&err];

        if (!g_aoPipeline || !g_compPipeline) {
            snprintf(g_statusStr, sizeof(g_statusStr), "PSO Err");
            return false;
        }
        g_mtlFormat = format;
    }

    if (!g_mtlCopyTex || !g_mtlAOTex || g_mtlW != w || g_mtlH != h || g_mtlCopyTex.pixelFormat != format) {
        Class tdCls = objc_getClass("MTLTextureDescriptor");
        if (!tdCls) return false;

        MTLTextureDescriptor *td = [tdCls texture2DDescriptorWithPixelFormat:format
                                                                       width:w
                                                                      height:h
                                                                   mipmapped:NO];
        td.usage = MTLTextureUsageShaderRead;
        td.storageMode = MTLStorageModePrivate;
        g_mtlCopyTex = [device newTextureWithDescriptor:td];

        MTLTextureDescriptor *aoTd = [tdCls texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                                         width:w / 2
                                                                        height:h / 2
                                                                     mipmapped:NO];
        aoTd.usage = MTLTextureUsageShaderRead | MTLTextureUsageRenderTarget;
        aoTd.storageMode = MTLStorageModePrivate;
        g_mtlAOTex = [device newTextureWithDescriptor:aoTd];

        g_mtlW = w;
        g_mtlH = h;
    }
    return (g_aoPipeline != nil && g_compPipeline != nil && g_mtlCopyTex != nil && g_mtlAOTex != nil);
}

static void ProcessMetalDrawable(id<MTLCommandBuffer> cmdBuf, id<MTLDrawable> drawable) {
    g_metalFrames++;
    if (!g_shaderEnabled || !cmdBuf || !drawable) return;
    if (![(id)drawable respondsToSelector:@selector(texture)]) return;

    id<MTLTexture> targetTex = [(id<CAMetalDrawable>)drawable texture];
    if (!targetTex) return;

    NSUInteger w = targetTex.width;
    NSUInteger h = targetTex.height;
    g_lastW = (int)w;
    g_lastH = (int)h;

    if (!SetupMetalPipelines(cmdBuf.device, targetTex.pixelFormat, w, h)) return;

    Class rpdCls = objc_getClass("MTLRenderPassDescriptor");
    if (!rpdCls) return;

    // 1. Salin frame layar dari targetTex ke g_mtlCopyTex
    id<MTLBlitCommandEncoder> blit = [cmdBuf blitCommandEncoder];
    if (!blit) return;
    [blit copyFromTexture:targetTex
              sourceSlice:0
              sourceLevel:0
             sourceOrigin:MTLOriginMake(0, 0, 0)
               sourceSize:MTLSizeMake(w, h, 1)
                toTexture:g_mtlCopyTex
         destinationSlice:0
         destinationLevel:0
        destinationOrigin:MTLOriginMake(0, 0, 0)];
    [blit endEncoding];

    ShaderUniforms u;
    u.aoIntensity = g_aoIntensity;
    u.aoRadius = g_aoRadius;
    u.bloomIntensity = g_bloomIntensity;
    u.gradingIntensity = g_gradingIntensity;
    u.fxaaIntensity = g_fxaaIntensity;
    u.resX = (float)w;
    u.resY = (float)h;
    u.pad0 = 0.0f;

    // 2. PASS 1: Hitung ReShade-Style Jittered AO ke g_mtlAOTex (Resolusi Setengah)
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

    // 3. PASS 2: FXAA + Bilateral AO Denoise + Bloom + Grading ke targetTex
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
    snprintf(g_statusStr, sizeof(g_statusStr), "Metal v7 OK");
}

// --- EXPORT UNTUK LUA FFI ---
extern "C" {
    __attribute__((visibility("default"))) void SetSSAOEnabled(bool enabled) { g_shaderEnabled = enabled; }
    __attribute__((visibility("default"))) void SetSSAOIntensity(float val) { g_aoIntensity = val; }
    __attribute__((visibility("default"))) void SetSSAORadius(float val) { g_aoRadius = val; }
    __attribute__((visibility("default"))) void SetFXAAIntensity(float val) { g_fxaaIntensity = val; }
    __attribute__((visibility("default"))) void SetBloomIntensity(float val) { g_bloomIntensity = val; }
    __attribute__((visibility("default"))) void SetGradingIntensity(float val) { g_gradingIntensity = val; }
    __attribute__((visibility("default"))) const char* GetSSAODebugInfo() {
        snprintf(g_debugBuffer, sizeof(g_debugBuffer),
                 "Metal:%d | Draw:%d | %dx%d | %s",
                 g_metalFrames, g_drawnFrames, g_lastW, g_lastH, g_statusStr);
        return g_debugBuffer;
    }
}

// --- HOOK METAL COMMAND BUFFER ---
static IMP orig_presentDrawable = NULL;
static IMP orig_presentDrawableAtTime = NULL;
static IMP orig_presentDrawableAfterMin = NULL;

static void hooked_presentDrawable(id self, SEL _cmd, id<MTLDrawable> drawable) {
    ProcessMetalDrawable((id<MTLCommandBuffer>)self, drawable);
    if (orig_presentDrawable) {
        ((void (*)(id, SEL, id<MTLDrawable>))orig_presentDrawable)(self, _cmd, drawable);
    }
}

static void hooked_presentDrawableAtTime(id self, SEL _cmd, id<MTLDrawable> drawable, CFTimeInterval time) {
    ProcessMetalDrawable((id<MTLCommandBuffer>)self, drawable);
    if (orig_presentDrawableAtTime) {
        ((void (*)(id, SEL, id<MTLDrawable>, CFTimeInterval))orig_presentDrawableAtTime)(self, _cmd, drawable, time);
    }
}

static void hooked_presentDrawableAfterMin(id self, SEL _cmd, id<MTLDrawable> drawable, CFTimeInterval dur) {
    ProcessMetalDrawable((id<MTLCommandBuffer>)self, drawable);
    if (orig_presentDrawableAfterMin) {
        ((void (*)(id, SEL, id<MTLDrawable>, CFTimeInterval))orig_presentDrawableAfterMin)(self, _cmd, drawable, dur);
    }
}

__attribute__((constructor))
static void InitGraphicsHooks() {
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
                if (m1) {
                    orig_presentDrawable = method_getImplementation(m1);
                    method_setImplementation(m1, (IMP)hooked_presentDrawable);
                }
                Method m2 = class_getInstanceMethod(cbCls, @selector(presentDrawable:atTime:));
                if (m2) {
                    orig_presentDrawableAtTime = method_getImplementation(m2);
                    method_setImplementation(m2, (IMP)hooked_presentDrawableAtTime);
                }
                Method m3 = class_getInstanceMethod(cbCls, @selector(presentDrawable:afterMinimumDuration:));
                if (m3) {
                    orig_presentDrawableAfterMin = method_getImplementation(m3);
                    method_setImplementation(m3, (IMP)hooked_presentDrawableAfterMin);
                }
            }
        }
    }
}
