/* A Lua program with numbers, tables, closures and string patterns. It is compiled once, and the machine runs it. */
#include "vf.h"

#include "lauxlib.h"
#include "lua.h"
#include "lualib.h"

static const char script[] =
    "local function primes(n)\n"
    "  local sieve, out = {}, {}\n"
    "  for i = 2, n do sieve[i] = true end\n"
    "  for i = 2, n do\n"
    "    if sieve[i] then\n"
    "      out[#out + 1] = i\n"
    "      for j = i * i, n, i do sieve[j] = false end\n"
    "    end\n"
    "  end\n"
    "  return out\n"
    "end\n"
    "local function bodies(steps)\n"
    "  local all = {{x=0,y=0,vx=0,vy=0,m=40}, {x=5,y=1,vx=0.1,vy=2.6,m=0.04}, {x=-9,y=2,vx=0.3,vy=-2,m=0.02}, {x=1,y=15,vx=-1.6,vy=0,m=0.03}}\n"
    "  for _ = 1, steps do\n"
    "    for i = 1, #all do\n"
    "      local a = all[i]\n"
    "      for j = i + 1, #all do\n"
    "        local b = all[j]\n"
    "        local dx, dy = a.x - b.x, a.y - b.y\n"
    "        local d2 = dx * dx + dy * dy\n"
    "        local f = 0.01 / (d2 * d2 ^ 0.5)\n"
    "        a.vx, a.vy = a.vx - dx * b.m * f, a.vy - dy * b.m * f\n"
    "        b.vx, b.vy = b.vx + dx * a.m * f, b.vy + dy * a.m * f\n"
    "      end\n"
    "    end\n"
    "    for _, b in ipairs(all) do b.x, b.y = b.x + 0.01 * b.vx, b.y + 0.01 * b.vy end\n"
    "  end\n"
    "  return all[2].x * 1000 + all[3].y\n"
    "end\n"
    "local function words(text)\n"
    "  local count, order = {}, {}\n"
    "  for w in text:gmatch('%a[%w_]*') do\n"
    "    w = w:lower()\n"
    "    if not count[w] then count[w] = 0; order[#order + 1] = w end\n"
    "    count[w] = count[w] + 1\n"
    "  end\n"
    "  table.sort(order, function(a, b) return count[a] > count[b] or count[a] == count[b] and a < b end)\n"
    "  local numbers = 0\n"
    "  for k, v in text:gmatch('(%w+)=(%d+)') do numbers = numbers + #k * tonumber(v) end\n"
    "  local masked, n = text:gsub('%d+%.%d+%.%d+%.%d+', '<ip>')\n"
    "  return order[1] .. order[2] .. order[#order], numbers, n, #masked\n"
    "end\n"
    "local function queue(n)\n"
    "  local heap, seed, sum = {}, 42, 0\n"
    "  local function less(a, b) return heap[a] < heap[b] end\n"
    "  for i = 1, n do\n"
    "    seed = (seed * 16807) % 2147483647\n"
    "    heap[#heap + 1] = seed >> 7 & 0xffff\n"
    "    local k = #heap\n"
    "    while k > 1 and less(k, k // 2) do heap[k], heap[k // 2] = heap[k // 2], heap[k]; k = k // 2 end\n"
    "    if i % 3 == 0 then\n"
    "      sum = sum * 31 + heap[1] & 0xffffffffff\n"
    "      heap[1] = heap[#heap]; heap[#heap] = nil\n"
    "      k = 1\n"
    "      while true do\n"
    "        local c = 2 * k\n"
    "        if c > #heap then break end\n"
    "        if c < #heap and less(c + 1, c) then c = c + 1 end\n"
    "        if not less(c, k) then break end\n"
    "        heap[k], heap[c] = heap[c], heap[k]; k = c\n"
    "      end\n"
    "    end\n"
    "  end\n"
    "  return sum\n"
    "end\n"
    "return function(text)\n"
    "  local p = primes(9000)\n"
    "  return string.format('%d %d %.17g %s %d %d %d', #p, p[#p], bodies(700), words(text)) .. ' ' .. queue(4500)\n"
    "end\n";

static lua_State *L;
static char text[12000], result[512];

static void setup(const char *data) {
    (void)data;
    static const char *const words[] = {"get", "Set", "user", "order", "Cache", "index", "config", "session_id", "token", "stream2", "worker", "queue", "the", "the", "a", "of"};
    size_t n = 0;
    while (n + 100 < sizeof text) {
        const char *a = words[vf_below(16)], *b = words[vf_below(16)];
        unsigned x = vf_below(256), y = vf_skewed(100000);
        n += (size_t)(vf_below(4) ? snprintf(text + n, 100, "%s %s, %s=%u ", a, b, b, y) : snprintf(text + n, 100, "10.%u.%u.7 %s %s.\n", x, y % 256, a, b));
    }
}

static void prepare(void) {
    if (L) lua_close(L);
    L = luaL_newstate();
    luaL_openlibs(L);
    VF_CHECK(luaL_loadbuffer(L, script, sizeof script - 1, "script") == LUA_OK && lua_pcall(L, 0, 1, 0) == LUA_OK);
    lua_pushstring(L, text);
}

VF_WORK void work_lua_scripts(void) {
    int bad = lua_pcall(L, 1, 1, 0);
    snprintf(result, sizeof result, "%d %s", bad, lua_tostring(L, -1));
}

static uint64_t digest(void) {
    VF_CHECK(!strncmp(result, "0 1117 8999 ", 12));
    return vf_bytes(0, result, strlen(result));
}

VF_MAIN(lua_scripts)
