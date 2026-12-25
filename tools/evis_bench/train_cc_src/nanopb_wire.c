/* Telemetry: messages of sensors, written one after the other with their lengths in front, and read again. */
#include "vf.h"

#include "pb_decode.h"
#include "pb_encode.h"

#include "nanopb_made.h"

PB_BIND(Position, Position, AUTO)
PB_BIND(Reading, Reading, AUTO)

enum { MESSAGES = 8000, ROOM = MESSAGES * 256 };

static Reading sent[MESSAGES], got[MESSAGES];
static uint8_t wire[ROOM];
static size_t size;

static void setup(const char *data) {
    static const char *const unit[] = {"mV", "degC", "rpm", "kPa", "m/s"};
    uint64_t now = 1766570400000;
    (void)data;
    for (int i = 0; i < MESSAGES; i++) {
        Reading *r = &sent[i];
        r->device = 1 + vf_skewed(3000);
        r->time = now += vf_skewed(2000);
        r->drift = (int64_t)vf_skewed(1 << 20) - (1 << 17);
        r->has_where = vf_below(4) == 0;
        if (r->has_where) r->where = (Position){(int32_t)vf_below(180000000) - 90000000, (int32_t)vf_below(360000000) - 180000000, vf_skewed(4000)};
        r->samples_count = (pb_size_t)vf_skewed(25);
        for (int k = 0, level = (int)vf_below(4000) - 2000; k < r->samples_count; k++) r->samples[k] = level += (int)vf_below(90) - 45;
        r->counters_count = (pb_size_t)vf_skewed(9);
        for (int k = 0; k < r->counters_count; k++) r->counters[k] = vf_skewed(1u << 30);
        r->payload.size = (pb_size_t)vf_skewed(49);
        for (int k = 0; k < r->payload.size; k++) r->payload.bytes[k] = (pb_byte_t)vf_next();
        strcpy(r->unit, unit[vf_below(5)]);
        r->check = (uint32_t)vf_next();
        r->alarm = vf_below(50) == 0;
    }
}

static void prepare(void) {
    memset(wire, 0, sizeof wire);
    memset(got, 0, sizeof got);
    size = 0;
}

VF_WORK void work_nanopb_wire(void) {
    pb_ostream_t out = pb_ostream_from_buffer(wire, sizeof wire);
    for (int i = 0; i < MESSAGES; i++) VF_CHECK(pb_encode_ex(&out, Reading_fields, &sent[i], PB_ENCODE_DELIMITED));
    size = out.bytes_written;
    pb_istream_t in = pb_istream_from_buffer(wire, size);
    for (int i = 0; i < MESSAGES; i++) VF_CHECK(pb_decode_ex(&in, Reading_fields, &got[i], PB_DECODE_DELIMITED));
    VF_CHECK(in.bytes_left == 0);
}

static uint64_t digest(void) {
    uint64_t sum = vf_bytes(0, wire, size);
    for (int i = 0; i < MESSAGES; i++) {
        const Reading *r = &got[i], *s = &sent[i];
        VF_CHECK(r->device == s->device && r->time == s->time && r->drift == s->drift && r->check == s->check && r->samples_count == s->samples_count && r->payload.size == s->payload.size);
        sum = vf_add(vf_add(vf_add(sum, r->device), r->time), (uint64_t)r->drift);
        sum = vf_add(sum, r->has_where ? (uint64_t)(uint32_t)r->where.latitude << 32 | (uint32_t)r->where.longitude : 1);
        sum = vf_add(vf_bytes(sum, r->samples, sizeof *r->samples * r->samples_count), r->where.altitude);
        sum = vf_bytes(vf_bytes(sum, r->counters, sizeof *r->counters * r->counters_count), r->payload.bytes, r->payload.size);
        sum = vf_add(vf_bytes(sum, r->unit, strlen(r->unit)), (uint64_t)r->check << 1 | r->alarm);
    }
    return sum;
}

VF_MAIN(nanopb_wire)
