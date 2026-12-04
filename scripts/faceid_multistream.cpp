// Reuse the application's actual detector, ArcFace, matching and OSD code.
#define main single_stream_main
#include "../src/deepstream_faceid.cpp"
#undef main
#include <iomanip>
#include <limits>

struct StreamMetrics {
    guint64 frames = 0, faces = 0, embeddings = 0, window_frames = 0;
    double current_fps = 0;
    std::chrono::steady_clock::time_point window_begin;
    std::chrono::steady_clock::time_point begin, end;
};
static std::vector<StreamMetrics> stream_metrics;
static bool all_warmed = false;
static bool tiled_display = false;
static int tile_columns = 4;
static guint64 aggregate_count = 0;
static std::chrono::steady_clock::time_point aggregate_begin, aggregate_end;

static GstPadProbeReturn multistream_probe(GstPad* pad, GstPadProbeInfo* info, gpointer user) {
    auto* buf = GST_PAD_PROBE_INFO_BUFFER(info);
    auto* batch = buf ? gst_buffer_get_nvds_batch_meta(buf) : nullptr;
    if (batch) {
        for (auto* l = batch->frame_meta_list; l; l = l->next) {
            auto* frame = static_cast<NvDsFrameMeta*>(l->data);
            if (!frame || frame->source_id >= stream_metrics.size()) continue;
            auto now = std::chrono::steady_clock::now();
            auto& metric = stream_metrics[frame->source_id];
            ++metric.frames;
            if (metric.frames == 1) metric.window_begin = now;
            ++metric.window_frames;
            double interval = std::chrono::duration<double>(now - metric.window_begin).count();
            if (interval >= 1.0) {
                metric.current_fps = metric.window_frames / interval;
                metric.window_frames = 0;
                metric.window_begin = now;
            }
            if (metric.frames == 31) metric.begin = now;
            metric.end = now;
            for (auto* obj = frame->obj_meta_list; obj; obj = obj->next) {
                ++metric.faces;
                std::vector<float> embedding;
                if (extract_embedding_from_obj(static_cast<NvDsObjectMeta*>(obj->data), embedding))
                    ++metric.embeddings;
            }
            if (!all_warmed) {
                all_warmed = std::all_of(stream_metrics.begin(), stream_metrics.end(),
                    [](const StreamMetrics& m) { return m.frames > 30; });
                if (all_warmed) aggregate_begin = now;
            }
            if (all_warmed) {
                ++aggregate_count;
                aggregate_end = now;
            }
        }
    }
    auto result = osd_sink_pad_buffer_probe(pad, info, user);
    // Replace the original full-frame FPS label with fixed labels on the mosaic.
    if (tiled_display && batch) {
        for (auto* l = batch->frame_meta_list; l; l = l->next) {
            auto* frame = static_cast<NvDsFrameMeta*>(l->data);
            for (auto* d = frame->display_meta_list; d; d = d->next)
                static_cast<NvDsDisplayMeta*>(d->data)->num_labels = 0;
        }
    }
    return result;
}

static GstPadProbeReturn tiled_labels_probe(GstPad*, GstPadProbeInfo* info, gpointer) {
    auto* buf = GST_PAD_PROBE_INFO_BUFFER(info);
    auto* batch = buf ? gst_buffer_get_nvds_batch_meta(buf) : nullptr;
    if (!batch || !batch->frame_meta_list) return GST_PAD_PROBE_OK;
    auto* frame = static_cast<NvDsFrameMeta*>(batch->frame_meta_list->data);
    auto* display = nvds_acquire_display_meta_from_pool(batch);
    display->num_labels = static_cast<guint>(stream_metrics.size());
    int rows = (static_cast<int>(stream_metrics.size()) + tile_columns - 1) / tile_columns;
    for (guint i = 0; i < display->num_labels; ++i) {
        auto& text = display->text_params[i];
        text.display_text = g_strdup_printf("VIDEO %02u | %.1f FPS", i + 1, stream_metrics[i].current_fps);
        text.x_offset = (i % tile_columns) * (1600 / tile_columns) + 12;
        text.y_offset = (i / tile_columns) * (900 / rows) + 10;
        text.font_params.font_name = const_cast<char*>("Sans");
        text.font_params.font_size = 18;
        text.font_params.font_color = {1.0, 1.0, 1.0, 1.0};
        text.set_bg_clr = 1;
        text.text_bg_clr = {0.02, 0.04, 0.07, 0.85};
    }
    nvds_add_display_meta_to_frame(frame, display);
    return GST_PAD_PROBE_OK;
}

int main(int argc, char** argv) {
    gst_init(&argc, &argv);
    std::string file;
    int streams = 1;
    bool realtime = false;
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--video" && i + 1 < argc) file = argv[++i];
        else if (arg == "--streams" && i + 1 < argc) {
            try { streams = std::stoi(argv[++i]); } catch (...) { streams = 0; }
        } else if (arg == "--display") tiled_display = true;
        else if (arg == "--realtime") realtime = true;
        else {
            std::cout << "Usage: " << argv[0] << " --video FILE --streams N (1..16) [--display] [--realtime]\n";
            return arg == "--help" ? 0 : 1;
        }
    }
    if (file.empty() || streams < 1 || streams > 16) return 1;
    gchar* absolute = g_canonicalize_filename(file.c_str(), nullptr);
    if (!g_file_test(absolute, G_FILE_TEST_IS_REGULAR)) {
        std::cerr << "[ERROR] Video missing: " << absolute << std::endl;
        g_free(absolute); return 1;
    }
    gchar* uri = gst_filename_to_uri(absolute, nullptr);
    g_free(absolute);
    if (!uri || !load_gallery(GALLERY_TXT)) { g_free(uri); return 1; }
    stream_metrics.resize(streams);
    tile_columns = static_cast<int>(std::ceil(std::sqrt(static_cast<double>(streams))));
    int tile_rows = (streams + tile_columns - 1) / tile_columns;
    // Keep PGIE/mux batch=1 to use the SAME fixed-batch engine as the baseline.
    // Sixteen decoders feed a shared round-robin mux and inference pipeline.
    std::string description =
        "nvstreammux name=mux batch-size=1 width=640 height=640 live-source=0 "
        "batched-push-timeout=40000 buffer-pool-size=4 ! "
        "nvinfer name=pgie config-file-path=" + PGIE_CONFIG + " ! "
        "nvinfer name=sgie config-file-path=" + SGIE_CONFIG + " ! " +
        (tiled_display ?
            "nvmultistreamtiler name=tiler rows=" + std::to_string(tile_rows) +
            " columns=" + std::to_string(tile_columns) + " width=1600 height=900 ! "
            "nvvideoconvert ! video/x-raw(memory:NVMM),format=RGBA ! nvdsosd name=osd ! "
            "queue leaky=downstream max-size-buffers=1 max-size-bytes=0 max-size-time=0 ! "
            "nveglglessink name=display sync=0 qos=0 " :
            std::string("nvdsosd name=osd ! fakesink sync=0 async=0 "));
    for (int i = 0; i < streams; ++i) {
        description += "uridecodebin uri=\"" + std::string(uri) + "\" ! "
            "queue max-size-buffers=2 max-size-bytes=0 max-size-time=0 ! " +
            std::string(realtime ? "identity sync=true signal-handoffs=false ! " : "") +
            "nvvideoconvert ! video/x-raw(memory:NVMM),format=NV12 ! mux.sink_" +
            std::to_string(i) + " ";
    }
    g_free(uri);
    std::cout << "[TEST] independent_decoders=" << streams
              << " mux_batch=1 pgie_batch=1 shared_models=true headless=" << (!tiled_display)
              << " realtime=" << realtime << " grid=" << tile_rows << "x" << tile_columns
              << " recognition_threshold=" << THRESHOLD << std::endl;
    GError* error = nullptr;
    GstElement* pipeline = gst_parse_launch(description.c_str(), &error);
    if (!pipeline || error) {
        std::cerr << "[ERROR] " << (error ? error->message : "No pipeline") << std::endl;
        if (error) g_error_free(error);
        if (pipeline) gst_object_unref(pipeline);
        return 1;
    }
    // Read source metadata before tiling combines it into one output frame.
    auto* sgie = gst_bin_get_by_name(GST_BIN(pipeline), "sgie");
    auto* pad = sgie ? gst_element_get_static_pad(sgie, "src") : nullptr;
    if (!pad) { if (sgie) gst_object_unref(sgie); gst_object_unref(pipeline); return 1; }
    gst_pad_add_probe(pad, GST_PAD_PROBE_TYPE_BUFFER, multistream_probe, nullptr, nullptr);
    gst_object_unref(pad); gst_object_unref(sgie);
    if (tiled_display) {
        auto* tiler = gst_bin_get_by_name(GST_BIN(pipeline), "tiler");
        auto* output = tiler ? gst_element_get_static_pad(tiler, "src") : nullptr;
        if (!output) { if (tiler) gst_object_unref(tiler); gst_object_unref(pipeline); return 1; }
        gst_pad_add_probe(output, GST_PAD_PROBE_TYPE_BUFFER, tiled_labels_probe, nullptr, nullptr);
        gst_object_unref(output); gst_object_unref(tiler);
    }
    auto* loop = g_main_loop_new(nullptr, FALSE);
    auto* bus = gst_pipeline_get_bus(GST_PIPELINE(pipeline));
    guint watch = gst_bus_add_watch(bus, bus_call, loop);
    gst_object_unref(bus);
    auto wall_start = std::chrono::steady_clock::now();
    if (gst_element_set_state(pipeline, GST_STATE_PLAYING) == GST_STATE_CHANGE_FAILURE)
        pipeline_failed = true;
    else g_main_loop_run(loop);
    double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - wall_start).count();
    double duration = std::chrono::duration<double>(aggregate_end - aggregate_begin).count();
    double aggregate_fps = all_warmed && aggregate_count > 1 && duration > 0 ?
        (aggregate_count - 1) / duration : 0;
    std::cout << std::fixed << std::setprecision(3);
    std::cout << "[RESULT] streams=" << streams << " complete=" << (!pipeline_failed)
              << " total_frames=" << total_frames << " aggregate_fps=" << aggregate_fps
              << " mean_fps_per_stream=" << aggregate_fps / streams
              << " measured_seconds=" << duration << " wall_seconds=" << wall << std::endl;
    for (int i = 0; i < streams; ++i) {
        const auto& m = stream_metrics[i];
        double seconds = std::chrono::duration<double>(m.end - m.begin).count();
        double fps = m.frames > 31 && seconds > 0 ? (m.frames - 31) / seconds : 0;
        std::cout << "[STREAM] id=" << i << " frames=" << m.frames
                  << " fps_after_warmup=" << fps << " faces=" << m.faces
                  << " embeddings=" << m.embeddings << std::endl;
        if (!m.frames) pipeline_failed = true;
    }
    gst_element_set_state(pipeline, GST_STATE_NULL);
    g_source_remove(watch);
    gst_object_unref(pipeline); g_main_loop_unref(loop);
    return pipeline_failed ? 1 : 0;
}
