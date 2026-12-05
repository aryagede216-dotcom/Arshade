#import <Foundation/Foundation.h>
#import <UIKit/UIKit.h>
#import <Metal/Metal.h>
#import <QuartzCore/QuartzCore.h>
#import <OpenGLES/EAGL.h>
#import <OpenGLES/ES3/gl.h>
#import <objc/runtime.h>
#include <dlfcn.h>
#include <time.h>
#include <stdio.h>

static bool g_shaderEnabled = false;
static float g_aoIntensity = 1.25f;
static float g_aoRadius = 1.00f;
static float g_fxaaIntensity = 1.00f;
static float g_bloomIntensity = 0.30f;
static float g_gradingIntensity = 0.75f;
static float g_roadGloss = 0.45f;
static float g_blurIntensity = 0.25f;
static float g_cloudIntensity = 0.65f;

static volatile int g_metalFrames = 0;
static volatile int g_drawnFrames = 0;
static int g_lastW = 0;
static int g_lastH = 0;
static char g_statusStr[64] = "Siap";
static char g_debugBuffer[512] = "";

struct ShaderUniforms {
    float aoIntensity;
    float aoRadius;
    float fxaaIntensity;
    float bloomIntensity;
    float gradingIntensity;
    float roadGloss;
    float blurIntensity;
    float cloudIntensity;
    float time;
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
    @"    float fxaaIntensity;\n"
    @"    float bloomIntensity;\n"
    @"    float gradingIntensity;\n"
    @"    float roadGloss;\n"
    @"    float blurIntensity;\n"
    @"    float cloudIntensity;\n"
    @"    float time;\n"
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
    @"inline float hash12(float2 p) {\n"
    @"    float3 p3 = fract(float3(p.xyx) * 0.1031);\n"
    @"    p3 += dot(p3, p3.yzx + 33.33);\n"
    @"    return fract((p3.x + p3.y) * p3.z);\n"
    @"}\n"
    @"inline float valueNoise(float2 p) {\n"
    @"    float2 i = floor(p);\n"
    @"    float2 f = fract(p);\n"
    @"    float2 u = f * f * (3.0 - 2.0 * f);\n"
    @"    float a = hash12(i);\n"
    @"    float b = hash12(i + float2(1.0, 0.0));\n"
    @"    float c = hash12(i + float2(0.0, 1.0));\n"
    @"    float d = hash12(i + float2(1.0, 1.0));\n"
    @"    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);\n"
    @"}\n"
    @"inline float fbmClouds(float2 p) {\n"
    @"    float v = 0.0;\n"
    @"    float amp = 0.5;\n"
    @"    float2 shift = float2(100.0, 100.0);\n"
    @"    for (int i = 0; i < 3; i++) {\n"
    @"        v += amp * valueNoise(p);\n"
    @"        p = p * 2.02 + shift;\n"
    @"        amp *= 0.5;\n"
    @"    }\n"
    @"    return v;\n"
    @"}\n"
    // --- PASS 1: AO ---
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
    @"    if (isHUD > 0.5 || u.aoIntensity <= 0.01) {\n"
    @"        return float4(0.0, centerLuma, isHUD, 1.0);\n"
    @"    }\n"
    @"    float2 poisson[12] = {\n"
    @"        float2(-0.326, -0.406), float2(-0.840, -0.074),\n"
    @"        float2(-0.696,  0.457), float2(-0.203,  0.621),\n"
    @"        float2( 0.962, -0.195), float2( 0.473, -0.480),\n"
    @"        float2( 0.519,  0.767), float2( 0.185, -0.893),\n"
    @"        float2( 0.507,  0.064), float2( 0.896,  0.412),\n"
    @"        float2(-0.322, -0.933), float2(-0.792, -0.598)\n"
    @"    };\n"
    @"    float angle = ignNoise(in.position.xy) * 6.2831853;\n"
    @"    float ca = cos(angle);\n"
    @"    float sa = sin(angle);\n"
    @"    float totalAO = 0.0;\n"
    @"    float baseRadius = max(4.0, u.aoRadius * 22.0);\n"
    @"    float normFactor = 1.0 / max(centerLuma + 0.15, 0.22);\n"
    @"    for (int i = 0; i < 12; i++) {\n"
    @"        float2 p = poisson[i];\n"
    @"        float2 rotP = float2(p.x * ca - p.y * sa, p.x * sa + p.y * ca);\n"
    @"        float2 sampleUV = clamp(uv + rotP * texel * baseRadius, float2(0.002), float2(0.998));\n"
    @"        float sampleLuma = getLuma(colorTex.sample(s, sampleUV).rgb);\n"
    @"        float diff = (sampleLuma - centerLuma) * normFactor;\n"
    @"        if (diff > 0.02) {\n"
    @"            totalAO += smoothstep(0.02, 0.5, diff) * (1.0 - smoothstep(0.6, 1.3, diff));\n"
    @"        }\n"
    @"    }\n"
    @"    totalAO = (totalAO / 12.0) * u.aoIntensity * 1.2;\n"
    @"    float horizonFade = smoothstep(0.15, 0.50, uv.y);\n"
    @"    float occlusion = clamp(totalAO * horizonFade, 0.0, 0.75);\n"
    @"    return float4(occlusion, centerLuma, isHUD, 1.0);\n"
    @"}\n"
    // --- PASS 2: COMPOSITE (INDEPENDENT PROCEDURAL CLOUDS) ---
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
    // 1. INDEPENDENT PROCEDURAL CLOUDS (Selalu muncul di area langit atas tanpa objek GTA)
    @"    if (!isHUD && u.cloudIntensity > 0.01 && uv.y < 0.48) {\n"
    @"        float horizonMask = 1.0 - smoothstep(0.25, 0.48, uv.y);\n"
    @"        float2 cloudUV = uv * float2(2.0, 1.2) + float2(u.time * 0.02, u.time * 0.008);\n"
    @"        float n1 = fbmClouds(cloudUV);\n"
    @"        float n2 = fbmClouds(cloudUV * 2.2 - float2(u.time * 0.01, 0.0));\n"
    @"        float density = smoothstep(0.42, 0.78, n1 * 0.65 + n2 * 0.35);\n"
    @"        float3 cloudColor = mix(float3(0.68, 0.75, 0.85), float3(0.98, 0.99, 1.0), n2);\n"
    @"        float cloudAlpha = density * horizonMask * u.cloudIntensity * 0.85;\n"
    @"        col = mix(col, cloudColor, cloudAlpha);\n"
    @"    }\n"
    // 2. FXAA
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
    // 3. TILT-SHIFT BLUR
    @"    if (!isHUD && u.blurIntensity > 0.01) {\n"
    @"        float distFromCenter = abs(uv.y - 0.52);\n"
    @"        float blurMask = smoothstep(0.22, 0.48, distFromCenter);\n"
    @"        if (blurMask > 0.01) {\n"
    @"            float2 bUV = clamp(uv + float2(0.0, texel.y * blurMask * u.blurIntensity * 4.0), float2(0.002), float2(0.998));\n"
    @"            float3 blurred = colorTex.sample(s, bUV).rgb;\n"
    @"            col = mix(col, blurred, blurMask * u.blurIntensity * 0.45);\n"
    @"        }\n"
    @"    }\n"
    // 4. JALAN MENGKILAT
    @"    if (!isHUD && u.roadGloss > 0.01 && uv.y > 0.56) {\n"
    @"        float lumaRoad = getLuma(col);\n"
    @"        if (lumaRoad < 0.35) {\n"
    @"            float2 rUV = clamp(uv - float2(0.0, 0.035), float2(0.002), float2(0.998));\n"
    @"            float3 reflection = colorTex.sample(s, rUV).rgb;\n"
    @"            float roadMask = smoothstep(0.56, 0.75, uv.y) * (1.0 - smoothstep(0.20, 0.35, lumaRoad));\n"
    @"            col = mix(col, reflection + float3(0.08), roadMask * u.roadGloss * 0.45);\n"
    @"        }\n"
    @"    }\n"
    // 5. MXAO
    @"    if (!isHUD && u.aoIntensity > 0.01) {\n"
    @"        float smoothAO = aoCenterData.r;\n"
    @"        col *= (1.0 - smoothAO);\n"
    @"    }\n"
    // 6. BLOOM
    @"    if (!isHUD && u.bloomIntensity > 0.01) {\n"
    @"        float3 bSample = colorTex.sample(s, clamp(uv + texel * 4.0, float2(0.002), float2(0.998))).rgb;\n"
    @"        float bLuma = getLuma(bSample);\n"
    @"        if (bLuma > 0.65) {\n"
    @"            col += bSample * u.bloomIntensity * 0.35;\n"
    @"        }\n"
    @"    }\n"
    // 7. COLOR GRADING
    @"    if (!isHUD && u.gradingIntensity > 0.01) {\n"
    @"        float3 graded = clamp((col - 0.5) * (1.0 + 0.2 * u.gradingIntensity) + 0.5, 0.0, 1.0);\n"
    @"        col = mix(col, graded, u.gradingIntensity * 0.75);\n"
    @"    }\n"
    @"    return float4(clamp(col, 0.0, 1.0), base.a);\n"
    @"}\n";

static bool SetupMetalPipelines(id<MTLDevice> device, MTLPixelFormat format, NSUInteger w, NSUInteger h) {
    if (!device || format == MTLPixelFormatInvalid || w < 4 || h < 4) return false;

    if (!g_aoPipeline || !g_compPipeline || g_mtlFormat != format) {
        NSError *err = nil;
        id<MTLLibrary> lib = [device newLibraryWithSource:kMetalShaderSource options:nil error:&err];
        if (!lib) return false;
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

    id<MTLBlitCommandEncoder> blit = [cmdBuf blitCommandEncoder];
    if (!blit) return;
    [blit copyFromTexture:targetTex sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0,0,0)
               sourceSize:MTLSizeMake(w,h,1) toTexture:g_mtlCopyTex destinationSlice:0 destinationLevel:0 destinationOrigin:MTLOriginMake(0,0,0)];
    [blit endEncoding];

    uint64_t nowNs = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
    float timeSec = (float)((nowNs % 3600000000000ULL) / 1000000000.0);

    ShaderUniforms u;
    u.aoIntensity = g_aoIntensity;
    u.aoRadius = g_aoRadius;
    u.fxaaIntensity = g_fxaaIntensity;
    u.bloomIntensity = g_bloomIntensity;
    u.gradingIntensity = g_gradingIntensity;
    u.roadGloss = g_roadGloss;
    u.blurIntensity = g_blurIntensity;
    u.cloudIntensity = g_cloudIntensity;
    u.time = timeSec;
    u.resX = (float)w;
    u.resY = (float)h;
    u.pad0 = 0.0f;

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
    snprintf(g_statusStr, sizeof(g_statusStr), "Metal v8.3 OK");
}

extern "C" {
    __attribute__((visibility("default"))) void SetSSAOEnabled(bool enabled) { g_shaderEnabled = enabled; }
    __attribute__((visibility("default"))) void SetSSAOIntensity(float val) { g_aoIntensity = val; }
    __attribute__((visibility("default"))) void SetSSAORadius(float val) { g_aoRadius = val; }
    __attribute__((visibility("default"))) void SetFXAAIntensity(float val) { g_fxaaIntensity = val; }
    __attribute__((visibility("default"))) void SetBloomIntensity(float val) { g_bloomIntensity = val; }
    __attribute__((visibility("default"))) void SetGradingIntensity(float val) { g_gradingIntensity = val; }
    __attribute__((visibility("default"))) void SetRoadGloss(float val) { g_roadGloss = val; }
    __attribute__((visibility("default"))) void SetBlurIntensity(float val) { g_blurIntensity = val; }
    __attribute__((visibility("default"))) void SetCloudIntensity(float val) { g_cloudIntensity = val; }
    __attribute__((visibility("default"))) const char* GetSSAODebugInfo() {
        snprintf(g_debugBuffer, sizeof(g_debugBuffer), "Metal:%d | Draw:%d | %dx%d | %s", g_metalFrames, g_drawnFrames, g_lastW, g_lastH, g_statusStr);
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
