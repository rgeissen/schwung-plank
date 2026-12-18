/*
 * Host-side tests for the Plank wrapper: build native, run on the workstation.
 *
 *   ./scripts/test.sh
 *
 * The wrapper is #included rather than linked so the tests can reach the
 * static tables (PARAMS, PLANK_FACTORY) the module's behaviour is defined by.
 * Everything here is reachable without a device: the DSP is deterministic and
 * needs no audio hardware, so "does a note make a sound" is a real assertion
 * and not a stand-in for playing it.
 */
#include "../src/dsp/plank_plugin.cpp"

#include <cstdio>
#include <cmath>
#include <string>
#include <vector>

static int g_fail = 0;
static int g_checks = 0;

static void ok(bool cond, const char *what) {
    g_checks++;
    if (!cond) { printf("  FAIL  %s\n", what); g_fail++; }
    else       { printf("  ok    %s\n", what); }
}

/* Render `ms` of audio and return peak amplitude, 0..1. */
static float render_peak(plugin_api_v2_t *api, void *inst, int ms) {
    const int frames = 128;
    int blocks = (MOVE_SAMPLE_RATE * ms / 1000) / frames;
    int16_t buf[frames * 2];
    float peak = 0.0f;
    for (int b = 0; b < blocks; b++) {
        api->render_block(inst, buf, frames);
        for (int i = 0; i < frames * 2; i++) {
            float v = fabsf(buf[i] / 32768.0f);
            if (v > peak) peak = v;
        }
    }
    return peak;
}

static void note_on(plugin_api_v2_t *api, void *inst, int note, int vel) {
    uint8_t msg[3] = {0x90, (uint8_t)note, (uint8_t)vel};
    api->on_midi(inst, msg, 3, 0);
}
static void note_off(plugin_api_v2_t *api, void *inst, int note) {
    uint8_t msg[3] = {0x80, (uint8_t)note, 0};
    api->on_midi(inst, msg, 3, 0);
}

static std::string get(plugin_api_v2_t *api, void *inst, const char *key) {
    char buf[16384];
    int n = api->get_param(inst, key, buf, sizeof(buf));
    if (n < 0) return std::string("<err>");
    return std::string(buf);
}


/* ---- protocol helpers ---- */
static void cc(plugin_api_v2_t *api, void *inst, int num, int val) {
    uint8_t msg[3] = {0xB0, (uint8_t)num, (uint8_t)val};
    api->on_midi(inst, msg, 3, 0);
}

static std::vector<float> render(plugin_api_v2_t *api, void *inst, int ms) {
    const int frames = 128;
    int blocks = (MOVE_SAMPLE_RATE * ms / 1000) / frames;
    std::vector<float> out;
    int16_t buf[frames * 2];
    for (int b = 0; b < blocks; b++) {
        api->render_block(inst, buf, frames);
        for (int i = 0; i < frames; i++) out.push_back(buf[i * 2] / 32768.0f);
    }
    return out;
}

static float peak_of(const std::vector<float> &x, size_t a, size_t b) {
    float p = 0; if (b > x.size()) b = x.size();
    for (size_t i = a; i < b; i++) if (fabsf(x[i]) > p) p = fabsf(x[i]);
    return p;
}

/* Fundamental by autocorrelation over [a, a+n), searching 25..400 Hz. */
static float pitch_hz(const std::vector<float> &x, size_t a, size_t n) {
    if (a + n + 2000 > x.size()) return 0;
    int lo = MOVE_SAMPLE_RATE / 400, hi = MOVE_SAMPLE_RATE / 25;
    double e0 = 0; for (size_t i = 0; i < n; i++) e0 += x[a + i] * x[a + i];
    if (e0 <= 0) return 0;
    int best = 0; double bestv = -1;
    for (int lag = lo; lag <= hi; lag++) {
        double c = 0;
        for (size_t i = 0; i < n; i++) c += x[a + i] * x[a + i + lag];
        if (c > bestv * 1.02) { bestv = c; best = lag; }
    }
    return best ? (float)MOVE_SAMPLE_RATE / best : 0;
}

static float semis(float hz, float ref) { return 12.0f * log2f(hz / ref); }

static void protocol_tests(plugin_api_v2_t *api) {
    printf("\n-- protocol (Plank PLAYER) --\n");
    void *inst = api->create_instance(NULL, NULL);
    const int B = 128;
    int16_t buf[B * 2];

    /* Reference pitch of the test note. */
    note_on(api, inst, 60, 100);
    std::vector<float> ref = render(api, inst, 400);
    float f60 = pitch_hz(ref, 4000, 4096);
    note_off(api, inst, 60);
    render(api, inst, 1500);
    printf("        note 60 measures %.1f Hz\n", f60);
    ok(f60 > 20, "the reference note has a pitch");

    /* 1. A release and a press of the SAME note in one block still pluck. */
    note_on(api, inst, 60, 100);
    render(api, inst, 250);
    note_off(api, inst, 60); note_on(api, inst, 60, 100);   /* same block */
    std::vector<float> rp = render(api, inst, 250);
    float after = peak_of(rp, 0, 2400);
    note_off(api, inst, 60); render(api, inst, 1500);
    note_on(api, inst, 60, 100);
    float fresh = peak_of(render(api, inst, 60), 0, 2400);
    note_off(api, inst, 60); render(api, inst, 1500);
    printf("        same-block repeat %.3f vs fresh %.3f\n", after, fresh);
    ok(after > fresh * 0.6f, "a same-block release+press re-plucks");

    /* 2. A ghost note is much quieter than the same note played. */
    cc(api, inst, CC_GHOST, 127);
    note_on(api, inst, 60, 100);
    float ghost = peak_of(render(api, inst, 200), 0, 9600);
    note_off(api, inst, 60); render(api, inst, 1500);
    printf("        ghost %.3f vs fresh %.3f\n", ghost, fresh);
    ok(ghost < fresh * 0.6f && ghost > 0.002f, "a ghost note is a quiet dead note");
    note_on(api, inst, 60, 100);
    float next = peak_of(render(api, inst, 60), 0, 2400);
    note_off(api, inst, 60); render(api, inst, 1500);
    ok(next > fresh * 0.8f, "... and only the one note: the next is open");

    /* 3. A hammer-on changes pitch without a new pluck. */
    note_on(api, inst, 60, 100);
    std::vector<float> pre = render(api, inst, 300);
    float ring = peak_of(pre, pre.size() - 2400, pre.size());
    cc(api, inst, CC_LEGATO_NEXT, 1);
    note_on(api, inst, 62, 100); note_off(api, inst, 60);
    std::vector<float> hm = render(api, inst, 400);
    printf("        hammer peak %.3f vs ringing %.3f\n", peak_of(hm, 0, 2400), ring);
    float fh = pitch_hz(hm, 4000, 4096);
    printf("        hammer lands %.2f st up\n", semis(fh, f60));
    ok(fabsf(semis(fh, f60) - 2.0f) < 0.4f, "a hammer-on lands on the new note");
    ok(peak_of(hm, 0, 2400) < ring * 1.3f, "... without the attack of a pluck");
    note_off(api, inst, 62); render(api, inst, 1500);

    /* 4. A slide in from 5 below starts low and arrives. */
    cc(api, inst, CC_SLIDE_IN, 5);
    note_on(api, inst, 60, 100);
    std::vector<float> si = render(api, inst, 600);
    float fs0 = pitch_hz(si, 0, 480);           /* the first 10 ms */
    float fs1 = pitch_hz(si, 14400, 4096);      /* after 300 ms */
    printf("        slide-in starts %.2f st, ends %.2f st\n", semis(fs0, f60), semis(fs1, f60));
    ok(semis(fs0, f60) < -3.0f, "a slide-in starts below the note");
    ok(fabsf(semis(fs1, f60)) < 0.4f, "... and arrives on it");
    note_off(api, inst, 60); render(api, inst, 1500);

    /* 5. A fall-off drops away after release, then goes quiet. */
    cc(api, inst, CC_FALL, 127);
    note_on(api, inst, 60, 100);
    render(api, inst, 300);
    note_off(api, inst, 60);
    std::vector<float> fo = render(api, inst, 600);
    float ff = pitch_hz(fo, 4800, 2048);
    printf("        fall-off at 100 ms: %.2f st\n", semis(ff, f60));
    ok(semis(ff, f60) < -2.0f, "a fall-off drops in pitch after release");
    note_on(api, inst, 60, 100);   /* and the next note is not falling */
    std::vector<float> nx = render(api, inst, 400);
    ok(fabsf(semis(pitch_hz(nx, 4000, 4096), f60)) < 0.4f, "... and the next note is in tune");
    note_off(api, inst, 60); render(api, inst, 1500);

    /* 6. An override is played, read back, and never saved. */
    std::string tone0 = get(api, inst, "tone");
    cc(api, inst, CC_TONE, 127);
    ok(get(api, inst, "tone") == "100.000", "get_param shows the override");
    std::string st = get(api, inst, "state");
    { size_t k = st.find("\"tone\""); printf("        state: %s\n", st.substr(k, 20).c_str()); }
    ok(st.find("\"tone\":" + tone0.substr(0, tone0.size() - 3) ) != std::string::npos, "state keeps the saved value");
    api->set_param(inst, "tone", "30");
    ok(get(api, inst, "tone") == "30.000", "turning the knob takes it back");
    cc(api, inst, CC_SUSTAIN, 0);
    cc(api, inst, CC_CLEAR, 127);
    ok(get(api, inst, "sustain") == "100.000", "119 clears every override");

    /* 7. Stroke direction changes the waveform. */
    cc(api, inst, CC_STROKE, 1);
    note_on(api, inst, 60, 100);
    std::vector<float> dn = render(api, inst, 50);
    note_off(api, inst, 60); render(api, inst, 1500);
    cc(api, inst, CC_STROKE, 127);
    note_on(api, inst, 60, 100);
    std::vector<float> up = render(api, inst, 50);
    note_off(api, inst, 60); render(api, inst, 1500);
    double d = 0; for (size_t i = 0; i < dn.size(); i++) d += fabs(dn[i] - up[i]);
    ok(d / dn.size() > 0.002, "an upstroke is not a downstroke");

    /* 8. With no protocol at all, hand playing is unchanged: two overlapping
     * notes at one velocity do not re-pluck (upstream's legato roll). */
    note_on(api, inst, 60, 100);
    std::vector<float> pr = render(api, inst, 300);
    float ring2 = peak_of(pr, pr.size() - 2400, pr.size());
    note_on(api, inst, 62, 100);
    std::vector<float> roll = render(api, inst, 60);
    printf("        roll peak %.3f vs ringing %.3f\n", peak_of(roll, 0, 2400), ring2);
    ok(peak_of(roll, 0, 2400) < ring2 * 1.3f, "an overlapping roll still does not re-pluck");
    note_off(api, inst, 62); note_off(api, inst, 60);
    (void)buf;
    api->destroy_instance(inst);
}

/* live_string: what the string is doing, for a picture of it. */
static float field(const std::string &j, const char *k) {
    std::string pat = std::string("\"") + k + "\":";
    size_t at = j.find(pat);
    return at == std::string::npos ? -999.0f : (float)atof(j.c_str() + at + pat.size());
}
static void live_string_tests(plugin_api_v2_t *api) {
    void *inst = api->create_instance(NULL, NULL);
    std::string j = get(api, inst, "live_string");
    ok(field(j, "k") == -1.0f && field(j, "t") == -1.0f, "live_string: no note yet");
    note_on(api, inst, 52, 100);                         /* E3: key 52 on the string */
    render_peak(api, inst, 200);
    j = get(api, inst, "live_string");
    ok(field(j, "k") == 52.0f && field(j, "g") == 1.0f, "live_string: the key and the gate");
    ok(field(j, "t") > 0.15f && field(j, "t") < 0.25f, "live_string: seconds since the pluck");
    ok(field(j, "lv") > 0.01f, "live_string: the string's level while it rings");
    ok(field(j, "k0") == -1.0f, "live_string: the first note came from nowhere");
    note_on(api, inst, 55, 100);                         /* same velocity, held: re-pitched, not plucked */
    render_peak(api, inst, 50);
    j = get(api, inst, "live_string");
    ok(field(j, "k") == 55.0f && field(j, "k0") == 52.0f && field(j, "kt") < 0.1f, "live_string: where the key moved from");
    ok(field(j, "t") > 0.2f, "live_string: a same-velocity note held over does not pluck");
    note_off(api, inst, 55);
    render_peak(api, inst, 20);
    j = get(api, inst, "live_string");
    ok(field(j, "k") == 52.0f, "live_string: letting go hands the string back to the note below");
    api->set_param(inst, "altpick", "1");
    note_off(api, inst, 52);
    note_on(api, inst, 52, 90);
    note_off(api, inst, 52);
    note_on(api, inst, 52, 90);
    render_peak(api, inst, 20);
    j = get(api, inst, "live_string");
    ok(field(j, "up") == 1.0f && field(j, "t") < 0.05f, "live_string: an alternate stroke is an upstroke");
    api->destroy_instance(inst);
}

int main(void) {
    plugin_api_v2_t *api = move_plugin_init_v2(NULL);
    ok(api != NULL && api->api_version == 2, "plugin exports api v2");

    void *inst = api->create_instance(NULL, NULL);
    ok(inst != NULL, "instance created");

    /* ---- silence ---- */
    ok(render_peak(api, inst, 100) < 0.001f, "idle output is silent");

    /* ---- a note makes a sound, and the string rings after release ---- */
    note_on(api, inst, 48, 100);
    float peak = render_peak(api, inst, 500);
    ok(peak > 0.02f, "C3 pluck produces audio");
    printf("        peak = %.3f\n", peak);

    note_off(api, inst, 48);
    float tail = render_peak(api, inst, 100);
    ok(tail > 0.0f, "string still rings just after release");
    float gone = render_peak(api, inst, 4000);
    ok(gone < tail, "and decays");

    /* ---- the playable window is enforced, keyswitches never sound ---- */
    api->set_param(inst, "all_notes_off", "1");
    render_peak(api, inst, 2000);
    note_on(api, inst, 47, 110);            /* one below C3 */
    ok(render_peak(api, inst, 200) < 0.001f, "B2 (below range) is ignored");
    note_off(api, inst, 47);
    note_on(api, inst, KS_MUTE, 110);
    ok(render_peak(api, inst, 200) < 0.001f, "the Mute keyswitch does not sound");
    note_off(api, inst, KS_MUTE);

    /* ---- a keyswitch and the latch drive the same Faust button ---- */
    plank_t *c = (plank_t *)inst;
    FAUSTFLOAT *zmute = c->bass_zones.find("Articulation_Mute");
    ok(zmute != NULL, "Articulation_Mute zone resolved");
    note_on(api, inst, KS_MUTE, 100);
    ok(*zmute >= 0.5f, "held keyswitch turns Mute on");
    note_off(api, inst, KS_MUTE);
    ok(*zmute < 0.5f, "releasing it turns Mute off");
    api->set_param(inst, "mute", "1");
    ok(*zmute >= 0.5f, "the latched param turns Mute on");
    /* The pad OVERRIDES the latch rather than adding to it: with Mute latched,
     * holding the pad lifts it for one note. */
    note_on(api, inst, KS_MUTE, 100);
    ok(*zmute < 0.5f, "holding the pad lifts a latched Mute");
    note_off(api, inst, KS_MUTE);
    ok(*zmute >= 0.5f, "releasing it restores the latch");
    ok(get(api, inst, "mute") == "1", "and the latch parameter itself never moved");
    api->set_param(inst, "mute", "0");
    ok(*zmute < 0.5f, "clearing the latch turns it off");

    /* ---- params reach the DSP, round-trip, and clamp ---- */
    api->set_param(inst, "bright", "80");
    FAUSTFLOAT *zb = c->bass_zones.find("Brightness");
    ok(zb && fabsf(*zb - 80.0f) < 0.01f, "brightness reaches the Faust zone");
    ok(get(api, inst, "bright") == "80.000", "and reads back");

    api->set_param(inst, "bright", "999");
    ok(get(api, inst, "bright") == "100.000", "over-range value clamps to max");
    api->set_param(inst, "gain", "-999");
    ok(get(api, inst, "gain") == "-60.000", "under-range value clamps to min");

    ok(api->get_param(inst, "no_such_param", (char *)alloca(64), 64) < 0,
       "an unknown key returns NEGATIVE, not 0");

    /* ---- EQ and Mix live in output.dsp, not bass.dsp ---- */
    api->set_param(inst, "eq3", "6");
    FAUSTFLOAT *zeq = c->out_zones.find("EQ_Band_3");
    ok(zeq && fabsf(*zeq - 6.0f) < 0.01f, "EQ band reaches the output DSP");

    /* ---- presets ---- */
    ok(PLANK_FACTORY_COUNT == 9, "all nine factory presets compiled in");
    ok(PLANK_FACTORY_PARAMS == PLANK_PARAM_COUNT,
       "the factory bank has one column per parameter");
    ok(std::string(PLANK_FACTORY[0].name) == "J-Bass", "slot 0 is J-Bass");

    api->set_param(inst, "preset", "3");
    ok(get(api, inst, "preset") == "3", "preset index round-trips");
    std::string pname = get(api, inst, "preset_name");
    ok(pname.size() > 0 && pname != "Init", "preset name is served");
    printf("        preset 3 = %s\n", pname.c_str());
    ok(get(api, inst, "preset_count") == "9", "preset_count is 9");

    /* A preset must actually move the sound, not just the index. */
    float pickup_before = c->value[(int)(find_param("pickup") - PARAMS)];
    api->set_param(inst, "preset", "1");   /* Defender: pickup 15.05 */
    float pickup_after = c->value[(int)(find_param("pickup") - PARAMS)];
    ok(fabsf(pickup_before - pickup_after) > 0.5f, "loading a preset moves parameters");

    /* Upstream's articulation is performance state: a preset leaves it alone.
     * The switches this port added are part of the patch, so a preset puts
     * them back to their defaults. */
    api->set_param(inst, "style", "Slap");
    api->set_param(inst, "mute", "1");
    api->set_param(inst, "legato", "1");
    api->set_param(inst, "glide", "1");
    api->set_param(inst, "frets", "0");
    api->set_param(inst, "altpick", "1");
    api->set_param(inst, "retrig", "1");
    api->set_param(inst, "preset", "5");
    ok(get(api, inst, "style") == "3", "a preset does not clear the playing style");
    ok(get(api, inst, "mute") == "1", "nor Mute");
    ok(get(api, inst, "legato") == "1", "nor Legato");
    ok(get(api, inst, "glide") == "0", "a preset resets Glide");
    ok(get(api, inst, "frets") == "1", "resets Frets to its default of ON");
    ok(get(api, inst, "altpick") == "0", "resets Alt Pick");
    ok(get(api, inst, "retrig") == "0", "resets Retrigger");
    /* The port's continuous additions ride the preset like any other value. */
    api->set_param(inst, "glide_ms", "300");
    api->set_param(inst, "ring", "80");
    api->set_param(inst, "preset", "2");
    ok(get(api, inst, "glide_ms") == "35.000", "and Glide Time goes back to 35 ms");
    ok(get(api, inst, "ring") == "0.000", "and Ring back to 0");
    api->set_param(inst, "style", "Off");
    api->set_param(inst, "mute", "0");
    api->set_param(inst, "legato", "0");

    /* ---- Style is ONE choice: the three Faust buttons are mutually exclusive.
     * params.lib folds them with max(), so two at once is a state the model
     * cannot represent — the enum is what stops the UI offering it. ---- */
    FAUSTFLOAT *zf = c->bass_zones.find("Articulation_Finger");
    FAUSTFLOAT *zp = c->bass_zones.find("Articulation_Pick");
    FAUSTFLOAT *zs = c->bass_zones.find("Articulation_Slap");
    ok(zf && zp && zs, "the three style zones resolve");
    api->set_param(inst, "style", "Pick");
    ok(*zp >= 0.5f && *zf < 0.5f && *zs < 0.5f, "Pick selects exactly one style");
    api->set_param(inst, "style", "2");            /* the same, as an index */
    ok(*zp >= 0.5f, "an enum index selects the same option");
    api->set_param(inst, "style", "Off");
    ok(*zf < 0.5f && *zp < 0.5f && *zs < 0.5f, "Off clears every style");

    /* A held style keyswitch wins while held, then hands back to the enum. */
    api->set_param(inst, "style", "Finger");
    note_on(api, inst, KS_SLAP, 100);
    ok(*zs >= 0.5f && *zf < 0.5f, "a held keyswitch overrides the enum");
    note_off(api, inst, KS_SLAP);
    ok(*zf >= 0.5f && *zs < 0.5f, "releasing it hands the string back to the enum");
    /* Rolling across two pads must not let the released one clear the held. */
    note_on(api, inst, KS_PICK, 100);
    note_on(api, inst, KS_SLAP, 100);
    note_off(api, inst, KS_PICK);
    ok(*zs >= 0.5f, "releasing a pad that is not the held one changes nothing");
    note_off(api, inst, KS_SLAP);
    api->set_param(inst, "style", "Off");

    /* ---- Ring: this port's release control ---- */
    FAUSTFLOAT *zring = c->bass_zones.find("Ring");
    ok(zring != NULL, "the Ring zone resolves");
    api->set_param(inst, "ring", "75");
    ok(fabsf(*zring - 75.0f) < 0.01f, "Ring reaches the DSP");
    ok(find_param("ring")->def == 0.0f, "Ring defaults to 0 — upstream's release");

    FAUSTFLOAT *zlet = c->bass_zones.find("Articulation_Ring");
    ok(zlet != NULL, "the Ring/Gate zone resolves");
    note_on(api, inst, KS_RING, 100);
    ok(*zlet >= 0.5f, "the G2 keyswitch rings the string out while held");
    note_off(api, inst, KS_RING);
    ok(*zlet < 0.5f, "and releases it");
    /* It is a PAD, not a latch: there is no parameter of that name, because
     * the Ring knob at 100 is the same value. */
    ok(find_param("let_ring") == NULL, "no latched Ring/Gate parameter exists");
    ok(api->get_param(inst, "let_ring", (char *)alloca(64), 64) < 0,
       "and asking for one returns negative");
    api->set_param(inst, "ring", "0");

    /* A released note must ring measurably longer with Ring up. Same note,
     * same velocity, same release point: only the knob differs. */
    {
        float tail[2];
        const float settings[2] = {0.0f, 100.0f};
        for (int k = 0; k < 2; k++) {
            void *t = api->create_instance(NULL, NULL);
            char v[8]; snprintf(v, sizeof(v), "%.0f", settings[k]);
            api->set_param(t, "ring", v);
            note_on(api, t, 48, 100);
            render_peak(api, t, 400);
            note_off(api, t, 48);
            render_peak(api, t, 150);          /* let the damping take hold */
            tail[k] = render_peak(api, t, 400);
            api->destroy_instance(t);
        }
        printf("        release tail: ring 0 = %.5f, ring 100 = %.5f\n", tail[0], tail[1]);
        ok(tail[1] > tail[0] * 2.0f, "Ring 100 leaves the string ringing after release");
    }

    /* ---- Ring's MAPPING, not just its endpoints ----
     * The endpoints were right under the first mapping too, so the test above
     * passed while the knob played dead: log-interpolating the efficiency is
     * linear in the decay RATE, and time is 1/rate, so 90% of the knob bought
     * 7x the ring and the last tenth bought 47x. What has to hold is that the
     * knob is roughly GEOMETRIC — each quarter multiplies the ring time by a
     * similar factor. ---- */
    {
        auto ring_time = [&](const char *ring) {
            void *t = api->create_instance(NULL, NULL);
            api->set_param(t, "ring", ring);
            note_on(api, t, 48, 100);
            int16_t buf[256];
            float lvl = 0;
            for (int b = 0; b < 140; b++) {
                api->render_block(t, buf, 128);
                if (b > 130)
                    for (int i = 0; i < 256; i++) {
                        float v = fabsf(buf[i] / 32768.0f);
                        if (v > lvl) lvl = v;
                    }
            }
            note_off(api, t, 48);
            float thresh = lvl * 0.01f;        /* -40 dB */
            int blocks = 0, quiet = 0;
            while (blocks < 2000) {
                float peak = 0;
                api->render_block(t, buf, 128);
                for (int i = 0; i < 256; i++) {
                    float v = fabsf(buf[i] / 32768.0f);
                    if (v > peak) peak = v;
                }
                blocks++;
                if (peak < thresh) { if (++quiet > 8) break; } else quiet = 0;
            }
            api->destroy_instance(t);
            return blocks * 128.0f / MOVE_SAMPLE_RATE;
        };
        float t0 = ring_time("0"), t50 = ring_time("50"), t100 = ring_time("100");
        printf("        ring time to -40dB: 0 = %.2fs, 50 = %.2fs, 100 = %.2fs\n",
               t0, t50, t100);
        ok(t50 > t0 * 3.0f, "Ring at 50 is already several times the minimum");
        ok(t100 > t50 * 2.0f, "and 100 is several times 50 — the knob is geometric");
    }

    /* ---- Glide and Frets ----
     * Upstream welded both to Legato. These assert the split by RENDERING a
     * note change and comparing the audio: a switch that reaches the DSP
     * changes the samples, and one that silently missed its zone does not.
     * (An earlier version of set_value returned before writing any toggle
     * without a keyswitch — which is exactly this bug, and it was invisible
     * from the parameter readback.) ---- */
    {
        FAUSTFLOAT *zg = c->bass_zones.find("Articulation_Glide");
        FAUSTFLOAT *zfr = c->bass_zones.find("Articulation_Frets");
        ok(zg && zfr, "the Glide and Frets zones resolve");
        api->set_param(inst, "glide", "1");
        ok(zg && *zg >= 0.5f, "Glide reaches the DSP");
        api->set_param(inst, "glide", "0");
        ok(zg && *zg < 0.5f, "and clears");
        ok(find_param("frets")->def == 1.0f, "Frets defaults ON (upstream's behaviour)");

        /* Render 48 -> 55 as an overlap, once per setting, and total the
         * absolute difference between the two renders. */
        auto render_change = [&](const char *key, const char *val, std::vector<int16_t> &out) {
            void *t = api->create_instance(NULL, NULL);
            api->set_param(t, key, val);
            note_on(api, t, 48, 100);
            int16_t buf[256];
            for (int b = 0; b < 140; b++) api->render_block(t, buf, 128);
            note_on(api, t, 55, 100);
            out.clear();
            for (int b = 0; b < 40; b++) {   /* ~115 ms, covers the 35 ms glide */
                api->render_block(t, buf, 128);
                out.insert(out.end(), buf, buf + 256);
            }
            api->destroy_instance(t);
        };
        auto diff = [](const std::vector<int16_t> &a, const std::vector<int16_t> &b) {
            double d = 0;
            for (size_t i = 0; i < a.size() && i < b.size(); i++) d += fabs((double)a[i] - b[i]);
            return d / (a.size() ? a.size() : 1);
        };
        std::vector<int16_t> off, on;
        render_change("glide", "0", off);
        render_change("glide", "1", on);
        double d_glide = diff(off, on);
        printf("        note change, mean sample diff: glide %.1f\n", d_glide);
        ok(d_glide > 10.0, "Glide alone changes how the pitch travels");

        /* Frets, with glide on in both renders: same journey, different path. */
        std::vector<int16_t> fret_on, fret_off;
        {
            void *t = api->create_instance(NULL, NULL);
            api->set_param(t, "glide", "1");
            api->set_param(t, "frets", "0");
            note_on(api, t, 48, 100);
            int16_t buf[256];
            for (int b = 0; b < 140; b++) api->render_block(t, buf, 128);
            note_on(api, t, 55, 100);
            for (int b = 0; b < 40; b++) {
                api->render_block(t, buf, 128);
                fret_off.insert(fret_off.end(), buf, buf + 256);
            }
            api->destroy_instance(t);
        }
        fret_on = on;   /* glide 1, frets at its default of ON */
        double d_frets = diff(fret_on, fret_off);
        printf("        glided change, mean sample diff: frets %.1f\n", d_frets);
        ok(d_frets > 10.0, "Frets changes the path of a glide");

        /* Glide Time: the same glide, taken slowly, must differ from the
         * default 35 ms — and with Glide OFF the time must do nothing at all,
         * because the DSP multiplies it by glideTerm. */
        auto render_glide = [&](const char *glide, const char *ms, std::vector<int16_t> &out) {
            void *t = api->create_instance(NULL, NULL);
            api->set_param(t, "glide", glide);
            api->set_param(t, "glide_ms", ms);
            note_on(api, t, 48, 100);
            int16_t buf[256];
            for (int b = 0; b < 140; b++) api->render_block(t, buf, 128);
            note_on(api, t, 55, 100);
            out.clear();
            for (int b = 0; b < 60; b++) {
                api->render_block(t, buf, 128);
                out.insert(out.end(), buf, buf + 256);
            }
            api->destroy_instance(t);
        };
        std::vector<int16_t> fast, slow, jump_a, jump_b;
        render_glide("1", "35", fast);
        render_glide("1", "400", slow);
        render_glide("0", "35", jump_a);
        render_glide("0", "400", jump_b);
        double d_time = diff(fast, slow), d_off = diff(jump_a, jump_b);
        printf("        glide time 35 vs 400 ms: %.1f (glide on), %.1f (glide off)\n",
               d_time, d_off);
        ok(d_time > 10.0, "Glide Time changes how long the glide takes");
        ok(d_off == 0.0, "and does nothing at all with Glide off");
        ok(find_param("glide_ms")->def == 35.0f, "Glide Time defaults to upstream's 35 ms");
    }

    /* ---- Alternate picking ----
     * The DSP is told one thing per note: Pick_Up, 0 or 1. Everything else
     * (which stroke, when the alternation restarts) is the wrapper's, so that
     * is what these assert — plus that the two strokes actually differ in the
     * audio, from two fresh instances so the noise generator starts in the
     * same state and the only difference is the direction. ---- */
    {
        FAUSTFLOAT *zp = c->bass_zones.find("Pick_Up");
        ok(zp != NULL, "the Pick_Up zone resolves");

        /* Off: every note is a downstroke. */
        api->set_param(inst, "altpick", "0");
        api->set_param(inst, "all_notes_off", "1");
        int all_down = 1;
        for (int i = 0; i < 4; i++) {
            note_on(api, inst, 48, 100); note_off(api, inst, 48);
            if (zp && *zp != 0.0f) all_down = 0;
        }
        ok(all_down, "with Alt Pick off every note is a downstroke");

        /* On: down, up, down, up — and a released string restarts on a down. */
        api->set_param(inst, "altpick", "1");
        api->set_param(inst, "all_notes_off", "1");
        float seq[4];
        note_on(api, inst, 48, 100);  seq[0] = zp ? *zp : -1;
        note_on(api, inst, 50, 100);  seq[1] = zp ? *zp : -1;
        note_on(api, inst, 52, 100);  seq[2] = zp ? *zp : -1;
        note_on(api, inst, 53, 100);  seq[3] = zp ? *zp : -1;
        printf("        stroke sequence: %.0f %.0f %.0f %.0f\n",
               seq[0], seq[1], seq[2], seq[3]);
        ok(seq[0] == 0 && seq[1] == 1 && seq[2] == 0 && seq[3] == 1,
           "Alt Pick alternates down, up, down, up");

        note_off(api, inst, 53); note_off(api, inst, 52);
        note_off(api, inst, 50); note_off(api, inst, 48);

        /* Releasing is NOT what restarts the count — picking is separate notes,
         * so a line played staccato has to keep alternating. ONE note, then
         * release, then the next: it has to come back up. (Four notes would
         * have left the count on a downstroke anyway and proved nothing —
         * which is what the first version of this check did.) */
        api->set_param(inst, "all_notes_off", "1");
        note_on(api, inst, 48, 100);
        ok(zp && *zp == 0.0f, "first note of a phrase is a downstroke");
        note_off(api, inst, 48);
        render_peak(api, inst, 60);
        note_on(api, inst, 48, 100);
        ok(zp && *zp == 1.0f, "a released note does not restart the alternation");
        note_off(api, inst, 48);

        /* A PAUSE does restart it. */
        render_peak(api, inst, kAltPickResetMs + 100);
        note_on(api, inst, 48, 100);
        ok(zp && *zp == 0.0f, "a pause puts the pick back on a downstroke");
        note_off(api, inst, 48);

        /* ... and a gap shorter than the pause does not. */
        api->set_param(inst, "all_notes_off", "1");
        note_on(api, inst, 48, 100); note_off(api, inst, 48);
        render_peak(api, inst, 120);
        note_on(api, inst, 50, 100);
        ok(zp && *zp == 1.0f, "a short gap between notes keeps alternating");

        /* A quarter note at 120 bpm is a 500 ms gap between attacks. Measured
         * from the last NOTE-ON, as this did first, that reset every note and
         * anything slower than eighths came out all downstrokes. The clock
         * only runs while nothing is sounding. */
        api->set_param(inst, "all_notes_off", "1");
        {
            int strokes[6];
            for (int i = 0; i < 6; i++) {
                note_on(api, inst, 48, 100);
                strokes[i] = (zp && *zp > 0.5f);
                render_peak(api, inst, 120);
                note_off(api, inst, 48);
                render_peak(api, inst, 380);      /* 500 ms apart in total */
            }
            int alternating = 1;
            for (int i = 0; i < 6; i++) if (strokes[i] != (i & 1)) alternating = 0;
            ok(alternating, "quarter notes at 120 bpm still alternate");
        }

        /* A note held longer than the reset must not reset the cycle either —
         * the player has not stopped, they are holding a note. */
        api->set_param(inst, "all_notes_off", "1");
        note_on(api, inst, 48, 100);
        render_peak(api, inst, kAltPickResetMs + 500);
        note_off(api, inst, 48);
        note_on(api, inst, 50, 100);
        ok(zp && *zp == 1.0f, "a long held note does not reset the alternation");
        api->set_param(inst, "all_notes_off", "1");
        api->set_param(inst, "all_notes_off", "1");

        /* The pad inverts the latch, like every other articulation pad. */
        api->set_param(inst, "altpick", "0");
        note_on(api, inst, KS_ALTPICK, 100);
        note_on(api, inst, 48, 100);
        note_on(api, inst, 50, 100);
        ok(zp && *zp == 1.0f, "holding the pad turns alternation on");
        note_off(api, inst, KS_ALTPICK);
        api->set_param(inst, "all_notes_off", "1");

        /* Down and up must actually sound different. */
        auto stroke = [&](int up, std::vector<int16_t> &out) {
            void *t = api->create_instance(NULL, NULL);
            plank_t *tc = (plank_t *)t;
            api->set_param(t, "style", "Pick");
            /* Steer the NEXT stroke rather than the zone: voice_note_on calls
             * advance_pick, which would overwrite a zone set directly here —
             * an earlier version of this test did exactly that and compared a
             * downstroke with itself. */
            api->set_param(t, "altpick", "1");
            tc->next_up = up;
            note_on(api, t, 48, 100);
            out.clear();
            int16_t buf[256];
            for (int b = 0; b < 60; b++) {
                api->render_block(t, buf, 128);
                out.insert(out.end(), buf, buf + 256);
            }
            api->destroy_instance(t);
        };
        std::vector<int16_t> down, up;
        stroke(0, down); stroke(1, up);
        double d = 0, mag = 0;
        for (size_t i = 0; i < down.size(); i++) {
            d += fabs((double)down[i] - up[i]);
            mag += fabs((double)down[i]);
        }
        printf("        down vs up: mean diff %.1f on mean level %.1f\n",
               d / down.size(), mag / down.size());
        ok(d / down.size() > 10.0, "a downstroke and an upstroke sound different");
    }

    /* ---- Retrigger ----
     * Faust fires the pluck on a RISING edge of Trigger, so a second note at
     * the SAME velocity while the first is held does not re-pluck. Retrigger
     * forces the edge by holding the zone at 0 for one rendered frame. ---- */
    {
        float attack[2];
        for (int k = 0; k < 2; k++) {
            void *t = api->create_instance(NULL, NULL);
            api->set_param(t, "retrig", k ? "1" : "0");
            note_on(api, t, 48, 100);
            render_peak(api, t, 400);              /* let the first note settle */
            /* Same note, same velocity: the case the edge detector eats. */
            note_on(api, t, 48, 100);
            attack[k] = render_peak(api, t, 40);
            api->destroy_instance(t);
        }
        printf("        same-velocity restrike: off = %.4f, retrig = %.4f\n",
               attack[0], attack[1]);
        ok(attack[1] > attack[0] * 1.2f, "Retrigger re-plucks a same-velocity restrike");
    }

    /* The forced edge must not cost a frame of audio: the block still renders
     * exactly the frames it was asked for, and none of them are dropped. */
    {
        void *t = api->create_instance(NULL, NULL);
        api->set_param(t, "retrig", "1");
        note_on(api, t, 48, 100);
        int16_t buf[128 * 2];
        for (int i = 0; i < 128 * 2; i++) buf[i] = 0x7777;   /* poison */
        api->render_block(t, buf, 128);
        int untouched = 0;
        for (int i = 0; i < 128 * 2; i++) if (buf[i] == 0x7777) untouched++;
        ok(untouched == 0, "a forced retrigger still fills every frame of the block");
        plank_t *tc = (plank_t *)t;
        ok(tc->pending_trigger < 0.0f, "and the pending edge is consumed by that block");
        api->destroy_instance(t);
    }

    /* Off by default: upstream's behaviour is what an untouched patch gets. */
    ok(find_param("retrig")->def == 0.0f, "Retrigger defaults to off");

    /* ---- state blob ---- */
    api->set_param(inst, "tone", "17");
    api->set_param(inst, "octave_transpose", "-1");
    std::string state = get(api, inst, "state");
    ok(state.find("\"tone\":17.0000") != std::string::npos, "state carries edited values");

    void *inst2 = api->create_instance(NULL, state.c_str());
    ok(inst2 != NULL, "a second instance restores from a state blob");
    ok(get(api, inst2, "tone") == "17.000", "restored value wins over the preset's");
    ok(get(api, inst2, "octave_transpose") == "-1", "octave transpose restored");
    api->destroy_instance(inst2);

    /* ---- the UI surface ---- */
    std::string uih = get(api, inst, "ui_hierarchy");
    ok(uih.find("\"root\"") != std::string::npos, "ui_hierarchy is served");
    std::string cp = get(api, inst, "chain_params");
    ok(cp.size() > 100 && cp[0] == '[', "chain_params is served");
    for (int i = 0; i < PLANK_PARAM_COUNT; i++) {
        std::string want = std::string("\"key\":\"") + PARAMS[i].key + "\"";
        if (cp.find(want) == std::string::npos) {
            printf("  FAIL  chain_params is missing %s\n", PARAMS[i].key);
            g_fail++;
        }
        g_checks++;
    }
    printf("  ok    chain_params declares every parameter\n");
    /* Percent params must declare max, or the shared formatter reads 50 as 5000%. */
    ok(cp.find("\"unit\":\"%\"") != std::string::npos &&
       cp.find("\"max\":100,\"default\":50,\"unit\":\"%\"") != std::string::npos,
       "percent params carry an explicit max");

    /* The hierarchy itself is checked by tests/hierarchy.test.mjs, which reads
     * the GENERATED module.json and can tell a level link from a param key.
     * A token scan lived here and had to be taught every level name by hand —
     * it failed the moment the pages were reorganised, for no defect. */

    api->destroy_instance(inst);
    protocol_tests(api);
    live_string_tests(api);

    printf("\n%d checks, %d failed\n", g_checks, g_fail);
    return g_fail ? 1 : 0;
}
