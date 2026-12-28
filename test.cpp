// checks that need no model. build like build.sh, with test.cpp for capture.cpp
#define main capture_main
#include "capture.cpp"
#undef main
#include <sys/wait.h>
#include <unistd.h>

static int failed = 0;
static void expect(bool ok, const std::string & what) { printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str()); failed += !ok; }

static bool dies(const char * layers) { // die() exits, so parse in a child
    fflush(stdout);
    if (!fork()) { fclose(stderr); parse_layers(layers, 24); _exit(0); }
    int st;
    wait(&st);
    return st != 0;
}

static double identity_error(float attn, float ffn, float resid) { // these values are layer 1; layers 0, 2 and 3 are good
    const float rows[4][3] = { { 0, 0, 1 }, { attn, ffn, resid }, { 0, 0, 6 }, { 0, 0, 6 } };
    Cap c;
    for (int il = 0; il < 4; il++) for (Kind k : { ATTN, FFN, RESID }) check_identity(c, k, il, &rows[il][k], 1);
    return c.err;
}

int main() {
    expect(identity_error(2, 3, 6) == 0, "identity: 1 + 2 + 3 = 6");
    expect(identity_error(2, 3, 7) > 1e-4, "identity: 1 + 2 + 3 != 7");
    expect(identity_error(NAN, 3, 6) > 1e-4, "identity: NaN in attn");
    expect(identity_error(2, NAN, 6) > 1e-4, "identity: NaN in ffn");
    expect(identity_error(2, 3, NAN) > 1e-4, "identity: NaN in resid");
    expect(identity_error(2, 3, INFINITY) > 1e-4, "identity: inf in resid");

    expect(parse_layers("15,3,23", 24) == std::vector<int>{ 15, 3, 23 }, "layers: 15,3,23");
    expect(parse_layers("15, 3 23,", 24) == std::vector<int>{ 15, 3, 23 }, "layers: spaces and a trailing comma");
    expect(parse_layers("", 24).empty(), "layers: none");
    expect(dies("24"), "layers: 24 is out of range");
    expect(dies("1,2,3,4,5,6,7,8,9"), "layers: more than 8");
    for (const char * s : { "5,5", "5,7,5" })
        expect(dies(s), std::string("layers: duplicate ") + s);
    for (const char * s : { "abc", "5,abc", ",5", "5-7", "15,-3", "4294967301" })
        expect(dies(s), std::string("layers: not a list ") + s);
    return failed != 0;
}
