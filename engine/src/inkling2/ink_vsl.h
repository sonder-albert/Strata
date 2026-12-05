// engine/src/inkling2/ink_vsl.h - vocab-shortlist resolution shared by the serve loop and every backend.
// MIT License - Copyright (c) 2026 Strata contributors
//
// Semantic contract (docs/inkling-optimization/vocab-shortlist-design.md):
//   - env gate INK_VOCAB_SHORTLIST=1, default off; inactive means bit-identical default paths.
//   - usable ONLY when the manifest embeds vocab_shortlist AND the unembed tensor rows match its
//     count; every mismatch is a hard error, never a silent fallback.
//   - logits live in the cropped space; emitted token ids = ids[crop_idx]; penalties index the
//     cropped row through rev[orig] (-1 = off-list = skip).
//   - input side (embed, tokenizer, prompt ids, KV) is untouched: all input tokens stay original ids.
#pragma once

#include <cstdint>
#include <cstdlib>
#include <string>
#include <vector>

#include "ink_manifest.h"

namespace ink2 {

struct InkVsl {
    bool active = false;
    std::vector<int32_t> ids;   // [n] crop-row -> original token id (the manifest vocab_shortlist)
    std::vector<int32_t> rev;   // [max_id+1] original token id -> crop row, -1 = off-list

    int n() const { return static_cast<int>(ids.size()); }
    // crop row -> original id; rows outside the table pass through unchanged (never produced in practice)
    int32_t map(int32_t crop) const {
        return (crop >= 0 && crop < n()) ? ids[(size_t)crop] : crop;
    }
    // original id -> crop row, -1 = off-list
    int32_t unmap(int32_t orig) const {
        return (orig >= 0 && (size_t)orig < rev.size()) ? rev[(size_t)orig] : -1;
    }
    bool contains(int32_t orig) const { return unmap(orig) >= 0; }
};

// Resolve the env gate against the manifest. `unembed_rows` = rows of model.llm.unembed.weight when
// the caller has the tensor table (0 = not checked yet; metal backend re-checks with the real count).
// Returns false with `err` set on every invalid combination:
//   - env on  + no manifest shortlist            -> error (nothing to activate)
//   - env on  + unembed rows != shortlist count  -> error (the crop does not match this weight file)
//   - env off + manifest shortlist present       -> error (the repacked unembed is cropped; the default
//     path would read past its rows — bit-identical-by-construction only holds for full-vocab files)
inline bool ink_vsl_resolve(const InkManifest& man, int64_t unembed_rows, InkVsl& out, std::string& err) {
    out = InkVsl();
    const bool env_on = [] {
        const char* e = std::getenv("INK_VOCAB_SHORTLIST");
        return e && e[0] == '1';
    }();
    const bool has = !man.vocab_shortlist.empty();
    if (!env_on) {
        if (has) {
            err = "INK_VOCAB_SHORTLIST is off but the model embeds vocab_shortlist — the unembed of this "
                  "file is cropped and cannot serve the default full-vocab path; set INK_VOCAB_SHORTLIST=1 "
                  "or use a non-repacked .strata";
            return false;
        }
        return true;   // inactive: default path, untouched
    }
    if (!has) {
        err = "INK_VOCAB_SHORTLIST=1 but the model manifest has no vocab_shortlist — refusing to guess "
              "(use a repacked .strata such as sq10-vsl24k)";
        return false;
    }
    const int64_t n = (int64_t)man.vocab_shortlist.size();
    if (unembed_rows > 0 && unembed_rows != n) {
        err = "INK_VOCAB_SHORTLIST=1: unembed rows " + std::to_string(unembed_rows) +
              " != shortlist count " + std::to_string(n) + " — weight file and shortlist disagree";
        return false;
    }
    if (n <= 0) {
        err = "INK_VOCAB_SHORTLIST=1: empty shortlist";
        return false;
    }
    out.ids = man.vocab_shortlist;
    int32_t mx = 0;
    for (int32_t id : out.ids) {
        if (id < 0) { err = "vocab_shortlist contains a negative id"; out = InkVsl(); return false; }
        if (id > mx) mx = id;
    }
    out.rev.assign((size_t)mx + 1, -1);
    for (size_t i = 0; i < out.ids.size(); ++i) {
        int32_t id = out.ids[i];
        if (out.rev[(size_t)id] >= 0) {
            err = "vocab_shortlist contains duplicate id " + std::to_string(id);
            out = InkVsl();
            return false;
        }
        out.rev[(size_t)id] = (int32_t)i;
    }
    out.active = true;
    return true;
}

}  // namespace ink2
