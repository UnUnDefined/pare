/* What the generator of nanopb 0.4 writes for this file, by hand, so that nobody needs protoc:
 *
 *   syntax = "proto3";
 *   message Position { sint32 latitude = 1; sint32 longitude = 2; uint32 altitude = 3; }
 *   message Reading {
 *     uint32 device = 1;  uint64 time = 2;  sint64 drift = 3;  Position where = 4;
 *     repeated sint32 samples = 5;   // packed, max_count:24
 *     repeated uint32 counters = 6;  // packed, max_count:8
 *     bytes payload = 7;             // max_size:48
 *     string unit = 8;               // max_size:12
 *     fixed32 check = 9;  bool alarm = 10;
 *   } */
#ifndef NANOPB_MADE_H
#define NANOPB_MADE_H

#include "pb.h"

#if PB_PROTO_HEADER_VERSION != 40
#error this was written for another version of nanopb
#endif

typedef struct _Position {
    int32_t latitude;
    int32_t longitude;
    uint32_t altitude;
} Position;

typedef PB_BYTES_ARRAY_T(48) Reading_payload_t;
typedef struct _Reading {
    uint32_t device;
    uint64_t time;
    int64_t drift;
    bool has_where;
    Position where;
    pb_size_t samples_count;
    int32_t samples[24];
    pb_size_t counters_count;
    uint32_t counters[8];
    Reading_payload_t payload;
    char unit[12];
    uint32_t check;
    bool alarm;
} Reading;

#define Position_FIELDLIST(X, a) \
X(a, STATIC,   SINGULAR, SINT32,   latitude,          1) \
X(a, STATIC,   SINGULAR, SINT32,   longitude,         2) \
X(a, STATIC,   SINGULAR, UINT32,   altitude,          3)
#define Position_CALLBACK NULL
#define Position_DEFAULT NULL

#define Reading_FIELDLIST(X, a) \
X(a, STATIC,   SINGULAR, UINT32,   device,            1) \
X(a, STATIC,   SINGULAR, UINT64,   time,              2) \
X(a, STATIC,   SINGULAR, SINT64,   drift,             3) \
X(a, STATIC,   OPTIONAL, MESSAGE,  where,             4) \
X(a, STATIC,   REPEATED, SINT32,   samples,           5) \
X(a, STATIC,   REPEATED, UINT32,   counters,          6) \
X(a, STATIC,   SINGULAR, BYTES,    payload,           7) \
X(a, STATIC,   SINGULAR, STRING,   unit,              8) \
X(a, STATIC,   SINGULAR, FIXED32,  check,             9) \
X(a, STATIC,   SINGULAR, BOOL,     alarm,            10)
#define Reading_CALLBACK NULL
#define Reading_DEFAULT NULL
#define Reading_where_MSGTYPE Position

extern const pb_msgdesc_t Position_msg;
extern const pb_msgdesc_t Reading_msg;
#define Position_fields &Position_msg
#define Reading_fields &Reading_msg

#endif
