APP:=deepstream_faceid_cpp

DS_PATH:=/opt/nvidia/deepstream/deepstream
CUDA_PATH:=/usr/local/cuda

CXX:=g++
CXXFLAGS:= -std=c++17 -Wall -O2 \
	-I$(DS_PATH)/sources/includes \
	-I$(CUDA_PATH)/include \
	$(shell pkg-config --cflags gstreamer-1.0 gstreamer-video-1.0 glib-2.0)

LDFLAGS:= \
	-L$(DS_PATH)/lib \
	-Wl,-rpath,$(DS_PATH)/lib \
	-lnvdsgst_meta \
	-lnvds_meta \
	-lnvinfer \
	$(shell pkg-config --libs gstreamer-1.0 gstreamer-video-1.0 glib-2.0 gobject-2.0)

SRC:=src/deepstream_faceid.cpp

all:
	$(CXX) $(CXXFLAGS) $(SRC) -o $(APP) $(LDFLAGS)

clean:
	rm -f $(APP)
