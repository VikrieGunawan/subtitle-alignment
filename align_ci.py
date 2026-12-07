#!/usr/bin/env python3
"""GitHub Actions batch audio-alignment script (small.en, vad_filter=False, global word DP)."""
import argparse
import difflib
import json
import os
import re
import subprocess
import time
import numpy as np
from faster_whisper import WhisperModel

NORM_MAP = {
    "gramma": "grandma", "grammas": "grandmas", "ma": "mom",
    "ya": "you", "yall": "you", "em": "them", "cuz": "because", "cause": "because",
    "kinda": "kind", "sorta": "sort", "outta": "out", "oughta": "ought",
    "gonna": "going", "gotta": "got", "wanna": "want", "gimme": "give", "lemme": "let",
    "movin": "moving", "livin": "living", "comin": "coming", "goin": "going",
    "nothin": "nothing", "lookin": "looking", "walkin": "walking", "talkin": "talking",
    "doin": "doing", "losin": "losing", "relaxin": "relaxing", "mornin": "morning",
    "freakin": "freaking", "takin": "taking", "makin": "making", "runnin": "running",
    "gettin": "getting", "havin": "having", "feelin": "feeling", "thinkin": "thinking",
    "0": "zero", "1": "one", "2": "two", "3": "three", "4": "four", "5": "five",
    "6": "six", "7": "seven", "8": "eight", "9": "nine", "10": "ten",
    "11": "eleven", "12": "twelve", "15": "fifteen", "20": "twenty", "100": "hundred",
}


def norm_word(w: str) -> str:
    w = re.sub(r"[^a-z0-9]", "", w.lower())
    if not w:
        return ""
    return NORM_MAP.get(w, w)


def extract_spoken_words(text: str):
    plain = re.sub(r"<[^>]+>", " ", text)
    plain = re.sub(r"\[[^\]]*\]", " ", plain).replace("♪", " ")
    out = []
    for tok in re.findall(r"[A-Za-z0-9']+", plain):
        nw = norm_word(tok)
        if nw:
            out.append((nw, tok))
    return out


def decode_ogg_f32(ogg_path: str) -> np.ndarray:
    pcm = subprocess.run([
        "ffmpeg", "-v", "error", "-i", ogg_path,
        "-f", "f32le", "-ac", "1", "-ar", "16000", "pipe:1"
    ], capture_output=True, check=True).stdout
    return np.frombuffer(pcm, dtype=np.float32)


def compute_rms_db(audio: np.ndarray, hop_sec: float = 0.05) -> np.ndarray:
    hop = int(16000 * hop_sec)
    n = len(audio) // hop
    if n <= 0:
        return np.array([], dtype=np.float32)
    frames = audio[:n * hop].reshape(n, hop)
    rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
    return 20.0 * np.log10(rms)


def run_asr(ogg_path: str, cache_path: str, model: WhisperModel):
    audio = decode_ogg_f32(ogg_path)
    rms_db = compute_rms_db(audio, 0.05)
    active_idx = np.where(rms_db > -45.0)[0]
    active_end = float((active_idx[-1] + 40) * 0.05) if len(active_idx) else len(audio) / 16000.0
    active_end = min(len(audio) / 16000.0, active_end)

    clip = audio[:int(active_end * 16000)]
    segs, _ = model.transcribe(
        clip,
        language="en",
        beam_size=1,
        best_of=1,
        vad_filter=False,
        word_timestamps=True,
        condition_on_previous_text=False,
        no_speech_threshold=0.95,
        log_prob_threshold=-2.0,
        compression_ratio_threshold=3.0,
    )
    words = []
    segments = []
    for s in segs:
        segments.append({"start": round(s.start, 3), "end": round(s.end, 3), "text": s.text.strip()})
        if s.words:
            for w in s.words:
                txt = w.word.strip()
                nw = norm_word(txt)
                if nw:
                    words.append({"start": round(w.start, 3), "end": round(w.end, 3), "word": txt, "norm": nw})
    data = {
        "active_end": round(active_end, 3),
        "audio_dur": round(len(audio) / 16000.0, 3),
        "segments": segments,
        "words": words,
    }
    with open(cache_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False)
    return data, rms_db


def word_sim(a: str, b: str) -> float:
    if a == b:
        return 1.0
    r = difflib.SequenceMatcher(None, a, b).ratio()
    if len(a) >= 3 and len(b) >= 3 and (a[:3] == b[:3]) and r >= 0.65:
        return r
    return r if r >= 0.72 else 0.0


def fuzzy_align_block(sub_seq, asr_seq):
    n, m = len(sub_seq), len(asr_seq)
    if n == 0 or m == 0:
        return []
    if n * m > 120000:
        sm = difflib.SequenceMatcher(None, sub_seq, asr_seq, autojunk=False)
        return [(b.a + k, b.b + k) for b in sm.get_matching_blocks() for k in range(b.size)]

    dp = [[0.0] * (m + 1) for _ in range(n + 1)]
    bt = [[0] * (m + 1) for _ in range(n + 1)]
    gap_pen = -0.35
    for i in range(1, n + 1):
        dp[i][0] = i * gap_pen
        bt[i][0] = 1
    for j in range(1, m + 1):
        dp[0][j] = j * gap_pen
        bt[0][j] = 2
    for i in range(1, n + 1):
        si = sub_seq[i - 1]
        for j in range(1, m + 1):
            sim = word_sim(si, asr_seq[j - 1])
            ms = dp[i - 1][j - 1] + (2.0 * sim if sim > 0 else -0.8)
            ds = dp[i - 1][j] + gap_pen
            ins = dp[i][j - 1] + gap_pen
            best, mv = ms, 0
            if ds > best:
                best, mv = ds, 1
            if ins > best:
                best, mv = ins, 2
            dp[i][j] = best
            bt[i][j] = mv

    pairs = []
    i, j = n, m
    while i > 0 or j > 0:
        mv = bt[i][j]
        if mv == 0 and i > 0 and j > 0:
            if word_sim(sub_seq[i - 1], asr_seq[j - 1]) >= 0.72:
                pairs.append((i - 1, j - 1))
            i -= 1
            j -= 1
        elif mv == 1 and i > 0:
            i -= 1
        else:
            j -= 1
    pairs.reverse()
    return pairs


def align_episode(ep_data: dict, asr_data: dict, rms_db: np.ndarray):
    cues = ep_data["body_cues"]
    asr_words = asr_data["words"]

    sub_words = []
    cue_word_counts = [0] * len(cues)
    for ci, c in enumerate(cues):
        toks = extract_spoken_words(c["text"])
        cue_word_counts[ci] = len(toks)
        for nw, _ in toks:
            sub_words.append((ci, nw))

    sub_norms = [x[1] for x in sub_words]
    asr_norms = [w["norm"] for w in asr_words]

    sm = difflib.SequenceMatcher(None, sub_norms, asr_norms, autojunk=False)
    blocks = [b for b in sm.get_matching_blocks() if b.size >= 2]

    global_pairs = []
    prev_s, prev_a = 0, 0
    for b in blocks:
        if b.a > prev_s and b.b > prev_a:
            for si, ai in fuzzy_align_block(sub_norms[prev_s:b.a], asr_norms[prev_a:b.b]):
                global_pairs.append((prev_s + si, prev_a + ai))
        for k in range(b.size):
            global_pairs.append((b.a + k, b.b + k))
        prev_s = b.a + b.size
        prev_a = b.b + b.size
    if prev_s < len(sub_norms) and prev_a < len(asr_norms):
        for si, ai in fuzzy_align_block(sub_norms[prev_s:], asr_norms[prev_a:]):
            global_pairs.append((prev_s + si, prev_a + ai))

    cue_matches = [[] for _ in range(len(cues))]
    matched_asr_set = set()
    for si, ai in global_pairs:
        ci = sub_words[si][0]
        cue_matches[ci].append(ai)
        matched_asr_set.add(ai)

    anchor_times = [None] * len(cues)
    for ci in range(len(cues)):
        ais = cue_matches[ci]
        if len(ais) >= 2:
            ts = [asr_words[a]["start"] for a in ais]
            med = float(np.median(ts))
            ais = [a for a in ais if abs(asr_words[a]["start"] - med) <= 5.0]
        if ais:
            anchor_times[ci] = [asr_words[ais[0]]["start"], asr_words[ais[-1]]["end"], len(ais)]

    conf_indices = [i for i, v in enumerate(anchor_times) if v is not None]
    for k in range(1, len(conf_indices) - 1):
        i_prev, i_cur, i_next = conf_indices[k - 1], conf_indices[k], conf_indices[k + 1]
        if anchor_times[i_cur][2] == 1:
            if not (anchor_times[i_prev][0] <= anchor_times[i_cur][0] <= anchor_times[i_next][0]):
                anchor_times[i_cur] = None

    anchors = [i for i, v in enumerate(anchor_times) if v is not None]
    min_body_start = 30.2 if ep_data["type"] == 1 else 0.05

    final_times = [[0.0, 0.0] for _ in range(len(cues))]
    for ci in range(len(cues)):
        if anchor_times[ci] is not None:
            s_t, e_t, _ = anchor_times[ci]
            orig_dur = max(0.8, cues[ci]["end"] - cues[ci]["start"])
            est_dur = max(e_t - s_t, min(orig_dur, 4.5) if cue_word_counts[ci] > 2 else e_t - s_t)
            final_times[ci] = [max(min_body_start, s_t - 0.08), max(s_t + 0.6, s_t + est_dur + 0.15)]

    for i in range(len(cues)):
        if anchor_times[i] is not None:
            continue
        p = max([a for a in anchors if a < i], default=None)
        n = min([a for a in anchors if a > i], default=None)
        est_dur = max(0.9, min(4.0, cues[i]["end"] - cues[i]["start"]))
        if p is not None and n is not None:
            orig_span = max(0.01, cues[n]["start"] - cues[p]["start"])
            new_span = max(0.01, final_times[n][0] - final_times[p][0])
            frac = (cues[i]["start"] - cues[p]["start"]) / orig_span
            est_s = final_times[p][0] + frac * new_span
            final_times[i] = [est_s, est_s + est_dur]
        elif n is not None:
            est_s = max(min_body_start, cues[i]["start"] + (final_times[n][0] - cues[n]["start"]))
            final_times[i] = [est_s, est_s + est_dur]
        elif p is not None:
            est_s = max(min_body_start, cues[i]["start"] + (final_times[p][0] - cues[p]["start"]))
            final_times[i] = [est_s, est_s + est_dur]
        else:
            final_times[i] = [cues[i]["start"], cues[i]["end"]]

    for i in range(len(final_times)):
        s_t, e_t = final_times[i]
        if i > 0 and s_t < final_times[i - 1][1] + 0.04:
            s_t = final_times[i - 1][1] + 0.04
        if i + 1 < len(final_times):
            next_s = final_times[i + 1][0]
            if e_t > next_s - 0.04:
                e_t = max(s_t + 0.45, next_s - 0.04)
            if s_t >= next_s - 0.04:
                s_t = max(final_times[i - 1][1] + 0.04 if i > 0 else min_body_start, next_s - 0.55)
                e_t = max(s_t + 0.45, next_s - 0.04)
        e_t = min(e_t, ep_data["duration"] - 0.1)
        s_t = min(s_t, e_t - 0.35)
        final_times[i] = [round(s_t, 3), round(e_t, 3)]

    ending_cues = list(ep_data["ending_song"])
    if ending_cues:
        base_end0 = ending_cues[0]["start"]
        win_lo = max(580.0, ep_data["duration"] - 125.0)
        win_hi = max(win_lo + 40.0, ep_data["duration"] - 60.0)
        end_offsets = {
            "sweat": 1.0, "eyes": 2.0, "hundred": 4.2, "flies": 5.0,
            "tree": 7.5, "branch": 9.3, "knees": 10.6, "chased": 12.2,
            "dogs": 13.0, "dog": 13.0, "frogs": 15.0, "frog": 15.0,
            "rash": 17.0, "dozen": 19.0, "eggs": 19.8,
            "splinters": 21.5, "splitters": 21.5, "tomorrow": 24.5,
        }
        ests = []
        for w in asr_words:
            if win_lo <= w["start"] <= win_hi and w["norm"] in end_offsets:
                ests.append(w["start"] - end_offsets[w["norm"]])
        song_start = float(np.median(ests)) if ests else base_end0
        if final_times:
            song_start = max(song_start, final_times[-1][1] + 0.15)
        delta = song_start - base_end0
        ending_cues = [
            {"start": round(c["start"] + delta, 3), "end": round(c["end"] + delta, 3), "text": c["text"]}
            for c in ending_cues
        ]

    full_cues = []
    idx = 1
    for c in ep_data["opening_theme"]:
        full_cues.append({"id": idx, "start": c["start"], "end": c["end"], "text": c["text"], "anchored": True})
        idx += 1
    for i, c in enumerate(cues):
        full_cues.append({"id": idx, "start": final_times[i][0], "end": final_times[i][1], "text": c["text"], "anchored": anchor_times[i] is not None})
        idx += 1
    for c in ending_cues:
        full_cues.append({"id": idx, "start": c["start"], "end": c["end"], "text": c["text"], "anchored": True})
        idx += 1

    unmatched_runs = []
    cur_run = []
    for ai, w in enumerate(asr_words):
        if w["start"] < min_body_start:
            continue
        if ending_cues and w["start"] >= ending_cues[0]["start"] - 1.0:
            continue
        covered = any(c["start"] - 1.2 <= w["start"] <= c["end"] + 1.2 for c in full_cues)
        if not covered and ai not in matched_asr_set:
            cur_run.append(w)
        else:
            if len(cur_run) >= 4:
                unmatched_runs.append({"start": cur_run[0]["start"], "end": cur_run[-1]["end"], "text": " ".join(x["word"] for x in cur_run)})
            cur_run = []
    if len(cur_run) >= 4:
        unmatched_runs.append({"start": cur_run[0]["start"], "end": cur_run[-1]["end"], "text": " ".join(x["word"] for x in cur_run)})

    silent_cues = 0
    for c in full_cues:
        i0 = max(0, int(c["start"] / 0.05))
        i1 = min(len(rms_db), int(c["end"] / 0.05) + 1)
        if i1 > i0 and float(np.max(rms_db[i0:i1])) < -38.0:
            silent_cues += 1

    stats = {
        "tag": ep_data["tag"],
        "body_cues": len(cues),
        "anchored": len(anchors),
        "anchor_pct": round(100.0 * len(anchors) / max(1, len(cues)), 1),
        "silent_cues": silent_cues,
        "unmatched_runs": unmatched_runs,
    }
    return full_cues, stats


BATCHES = {
    "b1": ["E11(A)", "E11(B)", "E12(A)", "E12(B)"],
    "b2": ["E13(A)", "E13(B)", "E14(A)", "E14(B)"],
    "b3": ["E15(A)", "E15(B)", "E16(A)", "E16(B)"],
    "b4": ["E17(A)", "E17(B)", "E18(A)", "E18(B)"],
    "b5": ["E19", "E20(A)", "E20(B)"],
}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--batch", choices=sorted(BATCHES.keys()), required=True)
    args = p.parse_args()
    tags = BATCHES[args.batch]

    os.makedirs("asr_cache", exist_ok=True)
    os.makedirs("en_aligned", exist_ok=True)

    t0 = time.time()
    model = WhisperModel("small.en", device="cpu", compute_type="int8", cpu_threads=4)
    print(f"Loaded small.en in {time.time()-t0:.1f}s", flush=True)

    for tag in tags:
        ep_data = json.load(open(os.path.join("en_clean", f"{tag}.json"), encoding="utf-8"))
        ogg_path = os.path.join("audio", f"{tag}.ogg")
        t1 = time.time()
        asr_data, rms_db = run_asr(ogg_path, os.path.join("asr_cache", f"{tag}.json"), model)
        full_cues, stats = align_episode(ep_data, asr_data, rms_db)
        with open(os.path.join("en_aligned", f"{tag}.json"), "w", encoding="utf-8") as f:
            json.dump({"tag": tag, "stats": stats, "cues": full_cues}, f, indent=2, ensure_ascii=False)
        print(
            f"[{tag}] {time.time()-t1:.1f}s | anchored={stats['anchored']}/{stats['body_cues']} "
            f"({stats['anchor_pct']}%) | silent={stats['silent_cues']} | unmatched={len(stats['unmatched_runs'])}",
            flush=True,
        )
        for ur in stats["unmatched_runs"]:
            print(f"   UNMATCHED {ur['start']:.1f}->{ur['end']:.1f}: {ur['text']}", flush=True)


if __name__ == "__main__":
    main()
