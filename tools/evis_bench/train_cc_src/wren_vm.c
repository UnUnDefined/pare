/* A script for the virtual machine of Wren: primes, a product of matrices, words that are counted, and a tree of objects. Compiled and run in a new machine. */
#include "vf.h"

#include "wren.h"

static const char *const script =
    "class Node {\n"
    "  construct new(depth, value) {\n"
    "    _value = value\n"
    "    if (depth > 0) {\n"
    "      _left = Node.new(depth - 1, value * 2)\n"
    "      _right = Node.new(depth - 1, value * 2 + 1)\n"
    "    }\n"
    "  }\n"
    "  walk(visit) {\n"
    "    if (_left != null) _left.walk(visit)\n"
    "    visit.call(_value)\n"
    "    if (_right != null) _right.walk(visit)\n"
    "  }\n"
    "}\n"
    "\n"
    "var sieve = Fn.new {|n|\n"
    "  var prime = List.filled(n + 1, true)\n"
    "  var i = 2\n"
    "  while (i * i <= n) {\n"
    "    if (prime[i]) {\n"
    "      var j = i * i\n"
    "      while (j <= n) {\n"
    "        prime[j] = false\n"
    "        j = j + i\n"
    "      }\n"
    "    }\n"
    "    i = i + 1\n"
    "  }\n"
    "  var sum = 0\n"
    "  for (k in 2..n) if (prime[k]) sum = sum + k\n"
    "  return sum\n"
    "}\n"
    "\n"
    "var matrix = Fn.new {|n, seed|\n"
    "  var m = []\n"
    "  for (i in 0...n) {\n"
    "    var row = []\n"
    "    for (j in 0...n) {\n"
    "      seed = (seed * 1103 + 12345) % 65536\n"
    "      row.add(seed / 256)\n"
    "    }\n"
    "    m.add(row)\n"
    "  }\n"
    "  return m\n"
    "}\n"
    "\n"
    "var multiply = Fn.new {|a, b|\n"
    "  var n = a.count\n"
    "  var c = []\n"
    "  for (i in 0...n) {\n"
    "    var from = a[i]\n"
    "    var row = List.filled(n, 0)\n"
    "    for (k in 0...n) {\n"
    "      var x = from[k]\n"
    "      var other = b[k]\n"
    "      for (j in 0...n) row[j] = row[j] + x * other[j]\n"
    "    }\n"
    "    c.add(row)\n"
    "  }\n"
    "  return c\n"
    "}\n"
    "\n"
    "System.print(\"primes %(sieve.call(12000))\")\n"
    "\n"
    "var product = multiply.call(matrix.call(26, 7), matrix.call(26, 11))\n"
    "var trace = 0\n"
    "for (i in 0...26) trace = trace + product[i][i]\n"
    "System.print(\"trace %(trace)\")\n"
    "\n"
    "var text = \"the quick brown fox jumps over the lazy dog while the other dog watches a fox run past the barn and over the hill \"\n"
    "var counts = {}\n"
    "for (word in (text * 12).split(\" \")) {\n"
    "  if (word.count > 0) counts[word] = (counts.containsKey(word) ? counts[word] : 0) + 1\n"
    "}\n"
    "var words = counts.keys.toList\n"
    "words.sort {|a, b| counts[a] == counts[b] ? a.bytes[0] < b.bytes[0] : counts[a] > counts[b] }\n"
    "System.print(\"words %(words.count) %(words[0]) %(counts[words[0]]) %(counts[\"fox\"])\")\n"
    "\n"
    "var tree = Node.new(10, 1)\n"
    "var sum = 0\n"
    "tree.walk {|value| sum = (sum * 31 + value) % 1000003 }\n"
    "System.print(\"tree %(sum)\")\n";

static char said[4096];
static size_t length;

static void setup(const char *data) { (void)data; }

static void prepare(void) {
    memset(said, 0, sizeof said);
    length = 0;
}

static void written(WrenVM *vm, const char *s) {
    size_t n = strlen(s);
    (void)vm;
    VF_CHECK(length + n < sizeof said);
    memcpy(said + length, s, n);
    length += n;
}

static void failed(WrenVM *vm, WrenErrorType type, const char *module, int line, const char *message) {
    (void)vm;
    fprintf(stderr, "%d %s:%d %s\n", (int)type, module ? module : "", line, message);
}

VF_WORK void work_wren_vm(void) {
    WrenConfiguration config;
    wrenInitConfiguration(&config);
    config.writeFn = written;
    config.errorFn = failed;
    WrenVM *vm = wrenNewVM(&config);
    VF_CHECK(wrenInterpret(vm, "main", script) == WREN_RESULT_SUCCESS);
    wrenFreeVM(vm);
}

static uint64_t digest(void) {
    VF_CHECK(!strncmp(said, "primes ", 7) && strstr(said, "\ntrace ") && strstr(said, "\nwords 17 the ") && strstr(said, "\ntree "));
    return vf_bytes(0, said, length);
}

VF_MAIN(wren_vm)
