#include "vf.h"
#include <mpack.h>
enum { N = 16000 };
static char wire[1024 * 1024];
static uint64_t in[N], out[N];
static size_t used;
static void setup(const char *data) {
    for (size_t i = 0; i < N; ++i) in[i] = vf_next();
}
static void prepare(void) {}
VF_WORK void work_mpack_rpc(void) {
    mpack_writer_t writer;
    mpack_writer_init(&writer, wire, sizeof wire);
    for (uint32_t i = 0; i < N; ++i) {
        mpack_start_array(&writer, 4);
        mpack_write_u32(&writer, 0);
        mpack_write_u32(&writer, i);
        mpack_write_cstr(&writer, "lookup");
        mpack_start_array(&writer, 1);
        mpack_write_u64(&writer, in[i]);
        mpack_finish_array(&writer);
        mpack_finish_array(&writer);
    }
    used = mpack_writer_buffer_used(&writer);
    VF_CHECK(mpack_writer_destroy(&writer) == mpack_ok);
    mpack_reader_t reader;
    mpack_reader_init_data(&reader, wire, used);
    for (uint32_t i = 0; i < N; ++i) {
        mpack_expect_array_match(&reader, 4);
        VF_CHECK(mpack_expect_u32(&reader) == 0 && mpack_expect_u32(&reader) == i);
        mpack_expect_cstr_match(&reader, "lookup");
        mpack_expect_array_match(&reader, 1);
        out[i] = mpack_expect_u64(&reader);
        mpack_done_array(&reader);
        mpack_done_array(&reader);
    }
    VF_CHECK(mpack_reader_destroy(&reader) == mpack_ok);
}
static uint64_t digest(void) {
    VF_CHECK(!memcmp(in, out, sizeof in));
    return vf_bytes(vf_bytes(0, out, sizeof out), wire, used);
}
VF_MAIN(mpack_rpc)
