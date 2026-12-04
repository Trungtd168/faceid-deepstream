#include <gst/gst.h>
#include <glib.h>

#include <chrono>
#include <iostream>
#include <fstream>
#include <sstream>
#include <vector>
#include <string>
#include <cmath>
#include <algorithm>

#include "nvdsmeta.h"
#include "gstnvdsmeta.h"
#include "gstnvdsinfer.h"
#include "nvdsinfer.h"

static const std::string PGIE_CONFIG = "/workspace/app/configs/config_infer_primary_yolov8n_face.txt";
static const std::string SGIE_CONFIG = "/workspace/app/configs/config_sgie_arcface.txt";
static const std::string GALLERY_TXT = "/workspace/app/face_gallery/gallery.txt";

static const std::string CAMERA_DEVICE = "/dev/video0";
static const float THRESHOLD = 0.5f;
static const int EMB_SIZE = 512;
static bool pipeline_failed = false;
static guint64 total_frames = 0;
static guint64 measured_frames = 0;
static std::chrono::steady_clock::time_point measured_start, measured_end;
static guint64 fps_frame_count = 0;
static double current_fps = 0.0;
static auto fps_last_time = std::chrono::steady_clock::now();

struct PersonEmbedding {
    std::string name;
    std::vector<float> emb;
};

static std::vector<PersonEmbedding> gallery;

static float l2_norm(const std::vector<float>& v) {
    float sum = 0.0f;
    for (float x : v) sum += x * x;
    return std::sqrt(sum) + 1e-12f;
}

static void normalize(std::vector<float>& v) {
    float n = l2_norm(v);
    for (float& x : v) x /= n;
}

static bool load_gallery(const std::string& path) {
    std::ifstream file(path);
    if (!file.is_open()) {
        std::cerr << "[ERROR] Cannot open gallery: " << path << std::endl;
        return false;
    }

    std::string line;
    while (std::getline(file, line)) {
        if (line.empty()) continue;

        std::istringstream iss(line);
        PersonEmbedding p;
        iss >> p.name;

        p.emb.resize(EMB_SIZE);
        for (int i = 0; i < EMB_SIZE; ++i) {
            if (!(iss >> p.emb[i])) {
                std::cerr << "[ERROR] Invalid gallery line for: " << p.name << std::endl;
                return false;
            }
        }

        normalize(p.emb);
        gallery.push_back(p);
    }

    std::cout << "[INFO] Loaded gallery:" << std::endl;
    for (const auto& p : gallery) {
        std::cout << "  - " << p.name << std::endl;
    }

    return !gallery.empty();
}

static float cosine_similarity(const std::vector<float>& a, const std::vector<float>& b) {
    float dot = 0.0f;
    for (int i = 0; i < EMB_SIZE; ++i) {
        dot += a[i] * b[i];
    }
    return dot;
}

static std::string recognize(const std::vector<float>& input_emb) {
    std::vector<float> emb = input_emb;
    normalize(emb);

    int best_idx = -1;
    float best_score = -1.0f;

    for (int i = 0; i < (int)gallery.size(); ++i) {
        float score = cosine_similarity(emb, gallery[i].emb);
        if (score > best_score) {
            best_score = score;
            best_idx = i;
        }
    }

    std::ostringstream label;
    label.setf(std::ios::fixed);
    label.precision(2);

    if (best_idx >= 0 && best_score >= THRESHOLD) {
        label << gallery[best_idx].name << " " << best_score;
    } else {
        label << "Unknown " << best_score;
    }

    return label.str();
}

static bool extract_embedding_from_obj(NvDsObjectMeta* obj_meta, std::vector<float>& out_emb) {
    for (NvDsMetaList* l_user = obj_meta->obj_user_meta_list; l_user != nullptr; l_user = l_user->next) {
        NvDsUserMeta* user_meta = (NvDsUserMeta*)l_user->data;
        if (!user_meta) continue;

        if (user_meta->base_meta.meta_type != NVDSINFER_TENSOR_OUTPUT_META) {
            continue;
        }

        NvDsInferTensorMeta* tensor_meta = (NvDsInferTensorMeta*)user_meta->user_meta_data;
        if (!tensor_meta) continue;

        if (tensor_meta->unique_id != 2) {
            continue;
        }

        for (unsigned int i = 0; i < tensor_meta->num_output_layers; i++) {
            NvDsInferLayerInfo* layer = &tensor_meta->output_layers_info[i];
            if (!layer) continue;

            int num_elements = 1;
            for (unsigned int d = 0; d < layer->inferDims.numDims; d++) {
                num_elements *= layer->inferDims.d[d];
            }

            if (num_elements < EMB_SIZE) {
                continue;
            }

            void* buf = layer->buffer;

            if (!buf && tensor_meta->out_buf_ptrs_host) {
                buf = tensor_meta->out_buf_ptrs_host[i];
            }

            if (!buf) {
                continue;
            }

            float* data = (float*)buf;
            out_emb.assign(data, data + EMB_SIZE);
            return true;
        }
    }

    return false;
}

static void add_fps_display(NvDsBatchMeta* batch_meta, NvDsFrameMeta* frame_meta) {
    auto now = std::chrono::steady_clock::now();
    if (total_frames++ == 0) fps_last_time = now;
    fps_frame_count++;
    // Ignore the first 30 frames to reduce startup effects.
    if (total_frames > 30) {
        if (measured_frames++ == 0) measured_start = now;
        measured_end = now;
    }
    double elapsed = std::chrono::duration<double>(now - fps_last_time).count();

    if (elapsed >= 1.0) {
        current_fps = fps_frame_count / elapsed;
        fps_frame_count = 0;
        fps_last_time = now;

        std::cout << "[FPS] " << current_fps << std::endl;
    }

    NvDsDisplayMeta* display_meta = nvds_acquire_display_meta_from_pool(batch_meta);
    display_meta->num_labels = 1;

    NvOSD_TextParams* txt_params = &display_meta->text_params[0];

    std::ostringstream oss;
    oss.setf(std::ios::fixed);
    oss.precision(1);
    oss << "FPS: " << current_fps;

    txt_params->display_text = g_strdup(oss.str().c_str());
    txt_params->x_offset = 20;
    txt_params->y_offset = 30;

    txt_params->font_params.font_name = (char*)"Serif";
    txt_params->font_params.font_size = 18;

    txt_params->font_params.font_color.red = 1.0;
    txt_params->font_params.font_color.green = 1.0;
    txt_params->font_params.font_color.blue = 0.0;
    txt_params->font_params.font_color.alpha = 1.0;

    txt_params->set_bg_clr = 1;
    txt_params->text_bg_clr.red = 0.0;
    txt_params->text_bg_clr.green = 0.0;
    txt_params->text_bg_clr.blue = 0.0;
    txt_params->text_bg_clr.alpha = 0.6;

    nvds_add_display_meta_to_frame(frame_meta, display_meta);
}

static GstPadProbeReturn osd_sink_pad_buffer_probe(
    GstPad* pad,
    GstPadProbeInfo* info,
    gpointer user_data
) {
    GstBuffer* buf = (GstBuffer*)info->data;
    if (!buf) return GST_PAD_PROBE_OK;

    NvDsBatchMeta* batch_meta = gst_buffer_get_nvds_batch_meta(buf);
    if (!batch_meta) return GST_PAD_PROBE_OK;

    for (NvDsMetaList* l_frame = batch_meta->frame_meta_list; l_frame != nullptr; l_frame = l_frame->next) {
        NvDsFrameMeta* frame_meta = (NvDsFrameMeta*)l_frame->data;
        if (!frame_meta) continue;

	add_fps_display(batch_meta, frame_meta);

        for (NvDsMetaList* l_obj = frame_meta->obj_meta_list; l_obj != nullptr; l_obj = l_obj->next) {
            NvDsObjectMeta* obj_meta = (NvDsObjectMeta*)l_obj->data;
            if (!obj_meta) continue;

            std::vector<float> emb;
            if (extract_embedding_from_obj(obj_meta, emb)) {
                std::string label = recognize(emb);

                if (obj_meta->text_params.display_text) {
                    g_free(obj_meta->text_params.display_text);
                }

                obj_meta->text_params.display_text = g_strdup(label.c_str());

                obj_meta->text_params.x_offset = (int)obj_meta->rect_params.left;
                obj_meta->text_params.y_offset = std::max(0, (int)obj_meta->rect_params.top - 10);

                obj_meta->text_params.font_params.font_name = (char*)"Serif";
                obj_meta->text_params.font_params.font_size = 16;

                obj_meta->text_params.font_params.font_color.red = 0.0;
                obj_meta->text_params.font_params.font_color.green = 1.0;
                obj_meta->text_params.font_params.font_color.blue = 0.0;
                obj_meta->text_params.font_params.font_color.alpha = 1.0;

                obj_meta->text_params.set_bg_clr = 1;
                obj_meta->text_params.text_bg_clr.red = 0.0;
                obj_meta->text_params.text_bg_clr.green = 0.0;
                obj_meta->text_params.text_bg_clr.blue = 0.0;
                obj_meta->text_params.text_bg_clr.alpha = 0.7;

                obj_meta->rect_params.border_width = 3;
                obj_meta->rect_params.border_color.red = 0.0;
                obj_meta->rect_params.border_color.green = 1.0;
                obj_meta->rect_params.border_color.blue = 0.0;
                obj_meta->rect_params.border_color.alpha = 1.0;
            }
        }
    }

    return GST_PAD_PROBE_OK;
}

static gboolean bus_call(GstBus* bus, GstMessage* msg, gpointer data) {
    GMainLoop* loop = (GMainLoop*)data;

    switch (GST_MESSAGE_TYPE(msg)) {
        case GST_MESSAGE_EOS:
            std::cout << "[INFO] End of stream" << std::endl;
            g_main_loop_quit(loop);
            break;

        case GST_MESSAGE_ERROR: {
            pipeline_failed = true;
            GError* err = nullptr;
            gchar* debug = nullptr;
            gst_message_parse_error(msg, &err, &debug);
            std::cerr << "[ERROR] " << err->message << std::endl;
            if (debug) std::cerr << "[DEBUG] " << debug << std::endl;
            g_error_free(err);
            g_free(debug);
            g_main_loop_quit(loop);
            break;
        }

        default:
            break;
    }

    return TRUE;
}

int main(int argc, char* argv[]) {
    gst_init(&argc, &argv);

    std::string video_path;
    bool realtime = false, headless = false;
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--video" && i + 1 < argc) video_path = argv[++i];
        else if (arg == "--realtime") realtime = true;
        else if (arg == "--headless") headless = true;
        else {
            std::cout << "Usage: " << argv[0]
                      << " [--video FILE] [--realtime] [--headless]" << std::endl;
            return arg == "--help" ? 0 : 1;
        }
    }
    if (realtime && headless) {
        std::cerr << "Use --headless without --realtime for benchmarking" << std::endl;
        return 1;
    }
    if (!load_gallery(GALLERY_TXT)) {
        std::cerr << "[ERROR] Gallery is empty or invalid" << std::endl;
        return 1;
    }

    std::string source;
    if (video_path.empty()) {
        source = "v4l2src device=" + CAMERA_DEVICE + " ! "
                 "image/jpeg,width=640,height=480,framerate=30/1 ! jpegdec ! "
                 "videoconvert ! nvvideoconvert ! ";
    } else {
        gchar* absolute = g_canonicalize_filename(video_path.c_str(), nullptr);
        if (!g_file_test(absolute, G_FILE_TEST_IS_REGULAR)) {
            std::cerr << "[ERROR] Video does not exist: " << absolute << std::endl;
            g_free(absolute);
            return 1;
        }
        gchar* uri = gst_filename_to_uri(absolute, nullptr);
        g_free(absolute);
        if (!uri) return 1;
        // uridecodebin links its video pad to nvvideoconvert; audio is unused.
        source = "uridecodebin uri=\"" + std::string(uri) + "\" ! queue ! nvvideoconvert ! ";
        g_free(uri);
    }
    std::string sink = headless ? "fakesink sync=0 async=0" :
                       (realtime ? "nveglglessink sync=1 qos=0" : "nveglglessink sync=0 qos=0");
    std::string pipeline_desc = source +
        "video/x-raw(memory:NVMM),format=NV12 ! mux.sink_0 "
        "nvstreammux name=mux batch-size=1 width=640 height=640 live-source=" +
        (video_path.empty() ? std::string("1") : std::string("0")) +
        " batched-push-timeout=40000 ! "
        "nvinfer name=pgie config-file-path=" + PGIE_CONFIG + " ! "
        "nvinfer name=sgie config-file-path=" + SGIE_CONFIG + " ! "
        "nvdsosd name=osd ! " + sink;
    std::cout << "[INFO] Mode: " << (video_path.empty() ? "webcam" : video_path)
              << ", speed: " << (realtime ? "real-time" : "unlimited")
              << ", display: " << (headless ? "off" : "on") << std::endl;

    std::cout << "[INFO] Creating pipeline..." << std::endl;

    GError* error = nullptr;
    GstElement* pipeline = gst_parse_launch(pipeline_desc.c_str(), &error);

    if (!pipeline || error) {
        std::cerr << "[ERROR] Failed to create pipeline" << std::endl;
        if (error) {
            std::cerr << error->message << std::endl;
            g_error_free(error);
        }
        if (pipeline) gst_object_unref(pipeline);
        return 1;
    }

    GstElement* osd = gst_bin_get_by_name(GST_BIN(pipeline), "osd");
    if (!osd) {
        std::cerr << "[ERROR] Cannot find nvdsosd" << std::endl;
        gst_object_unref(pipeline);
        return -1;
    }

    GstPad* osd_sink_pad = gst_element_get_static_pad(osd, "sink");
    if (!osd_sink_pad) {
        std::cerr << "[ERROR] Cannot get OSD sink pad" << std::endl;
        gst_object_unref(osd);
        gst_object_unref(pipeline);
        return -1;
    }

    gst_pad_add_probe(
        osd_sink_pad,
        GST_PAD_PROBE_TYPE_BUFFER,
        osd_sink_pad_buffer_probe,
        nullptr,
        nullptr
    );

    gst_object_unref(osd_sink_pad);
    gst_object_unref(osd);

    GMainLoop* loop = g_main_loop_new(nullptr, FALSE);

    GstBus* bus = gst_pipeline_get_bus(GST_PIPELINE(pipeline));
    gst_bus_add_watch(bus, bus_call, loop);
    gst_object_unref(bus);

    std::cout << "[INFO] Starting DeepStream C++ FaceID..." << std::endl;

    if (gst_element_set_state(pipeline, GST_STATE_PLAYING) == GST_STATE_CHANGE_FAILURE) {
        std::cerr << "[ERROR] Pipeline could not start" << std::endl;
        pipeline_failed = true;
    } else {
        g_main_loop_run(loop);
    }
    std::cout << "[BENCHMARK] Total processed frames: " << total_frames << std::endl;
    if (measured_frames > 1) {
        double seconds = std::chrono::duration<double>(measured_end - measured_start).count();
        std::cout << "[BENCHMARK] Average FPS after 30 warmup frames: "
                  << (measured_frames - 1) / seconds
                  << " (" << measured_frames << " frames, " << seconds << " s)"
                  << (pipeline_failed ? " [INCOMPLETE: pipeline error]" : "") << std::endl;
    }

    std::cout << "[INFO] Stopping..." << std::endl;

    gst_element_set_state(pipeline, GST_STATE_NULL);

    gst_object_unref(pipeline);
    g_main_loop_unref(loop);

    return pipeline_failed ? 1 : 0;
}
