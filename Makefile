ARCHS = arm64
TARGET = iphone:clang:latest:12.0

include $(THEOS)/makefiles/common.mk

TWEAK_NAME = AMLGraphics
AMLGraphics_FILES = AMLGraphics.mm
AMLGraphics_FRAMEWORKS = Foundation OpenGLES UIKit
AMLGraphics_CFLAGS = -fobjc-arc -O3

include $(THEOS_MAKE_PATH)/tweak.mk
