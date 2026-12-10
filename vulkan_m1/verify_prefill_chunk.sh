#!/bin/sh
# A/B gate for TF_VK_PREFILL_CHUNK (layer-major prefill) on a phone.
# The chunked prefill must give the same generated ids and the same logits_sha as the default token-major
# prefill on the same device; the script also prints prefill tok/s and the number of experts read from flash.
# Needs fold8-vk-chat and libtensorfold_vulkan.so from build_android_lib.sh pushed to /data/local/tmp.
# The phone must be free (no app holding the model): each run loads the whole engine.
# Prints the Android thermal status before and after every run and stops before a run at status >= 3.
#
#   ADB_SERIAL=... MODEL_DIR=/sdcard/.../files/model sh verify_prefill_chunk.sh
# Optional: CHUNK (default 64), MAXTOK (default 32), COOLDOWN seconds between runs (default 20),
#           OUT (local log dir, default ./prefill_chunk_logs).
set -eu
SERIAL="${ADB_SERIAL:?Set ADB_SERIAL to the adb serial of the phone}"
MODEL_DIR="${MODEL_DIR:-/sdcard/Android/data/${ANDROID_PACKAGE:?Set ANDROID_PACKAGE to the app id whose files/model folder holds the checkpoint, or set MODEL_DIR}/files/model}"
CHUNK="${CHUNK:-64}"
MAXTOK="${MAXTOK:-32}"
COOLDOWN="${COOLDOWN:-20}"
OUT="${OUT:-./prefill_chunk_logs}"
mkdir -p "$OUT"
TMP=$(mktemp -d)
trap 'rm -f "$TMP"/*.json; rmdir "$TMP"' EXIT

# Prompts: ~36 tokens, ~550 tokens, and a 3-turn chat that exercises multi-turn prefix reuse.
python3 - "$TMP" <<'PY'
import json, os, sys
d = sys.argv[1]
q = "What is the capital of Finland? Answer in one short sentence."
long = """Please read the following field notes from a small coastal research station and then write a short summary of the three most important findings, in plain language, with one sentence each.

Week one. The station sits on a rocky point where a cold current meets warmer water from the south. We installed four temperature loggers at depths of two, five, ten and twenty meters, and a salinity probe at five meters. The first readings showed a sharp layer near eight meters where the temperature dropped by almost four degrees within a single meter. Divers reported that visibility above the layer was poor, roughly three meters, while below it the water was clear enough to see fifteen meters. Plankton tows taken at dusk were dominated by copepods, with a few jellyfish larvae and a surprising number of fish eggs.

Week two. A storm passed on Tuesday and mixed the upper water. For two days the loggers at two and five meters read the same temperature, and the sharp layer moved down to about twelve meters. After the storm the plankton tows changed: diatoms bloomed quickly, turning the surface water slightly green, and copepod counts fell by half. The seabird survey counted fewer terns feeding near the point, but more gulls on the beach, probably because the storm had washed up crabs and mussels. We also replaced the salinity probe, which had been fouled by a thin film of algae.

Week three. Calm weather returned. The temperature layer moved back up to nine meters and became sharper again. Fish egg counts doubled compared with week one, and a local fisher told us that small herring had arrived in the bay earlier than usual. Our grazing experiment, in which we kept snails out of six small cages on the rocks, showed that algae grew three times thicker inside the cages than outside. Two of the cages were damaged by waves and had to be rebuilt, so those results are less reliable.

Week four. We compared our logger data with records from the same month ten years ago. The surface water is now on average one point two degrees warmer, and the sharp layer sits about two meters shallower than it did then. Older notebooks describe kelp forests on the northern side of the point; we found only scattered kelp plants and many sea urchins. The station manager suggested that warmer water and more urchins may be working together to keep the kelp from recovering, but we did not test that idea directly.

Finally, list one measurement you would add next season to test the kelp idea, and explain briefly why it would help."""
a1 = "The capital of Finland is Helsinki."
files = {
    "tfpc_p36.json": [{"role": "user", "content": q}],
    "tfpc_p500.json": [{"role": "user", "content": long}],
    "tfpc_t1.json": [{"role": "user", "content": q}],
    "tfpc_t2.json": [{"role": "user", "content": q}, {"role": "assistant", "content": a1}, {"role": "user", "content": "What country is it in?"}],
    "tfpc_t3.json": [{"role": "user", "content": q}, {"role": "assistant", "content": a1}, {"role": "user", "content": "What country is it in?"},
                     {"role": "assistant", "content": "Helsinki is in Finland."}, {"role": "user", "content": "Name one neighboring country in one word."}],
}
for name, msgs in files.items():
    with open(os.path.join(d, name), "w") as f:
        f.write(json.dumps(msgs))
PY
for f in "$TMP"/*.json; do adb -s "$SERIAL" push "$f" /data/local/tmp/ >/dev/null; done

thermal() {
  adb -s "$SERIAL" shell "dumpsys thermalservice | grep 'Thermal Status:' | head -n1" | tr -dc '0-9'
}

# run <label> "<extra env>" <prompt files...>
run() {
  label=$1; extra=$2; shift 2
  st=$(thermal)
  echo "THERMAL_BEFORE $label status=$st"
  if [ "${st:-0}" -ge 3 ]; then
    echo "STOP: thermal status $st >= 3 before $label"
    exit 3
  fi
  args=""
  for f in "$@"; do args="$args \"\$(cat /data/local/tmp/$f)\""; done
  adb -s "$SERIAL" shell "cd /data/local/tmp && LD_LIBRARY_PATH=/data/local/tmp $extra TF_VK_LOGITS_SHA=1 TF_VK_PRINT_IDS=1 TF_VK_CHAT_MAX_TOKENS=$MAXTOK ./fold8-vk-chat '$MODEL_DIR' $args" > "$OUT/$label.log" 2>&1 || true
  echo "THERMAL_AFTER $label status=$(thermal)"
  grep -E "VK_ENGINE_READY|VK_CHAT_PROFILE|VK_CHAT_IDS|VK_CHAT_DONE|VK_CHAT_ERROR|STOP|FATAL" "$OUT/$label.log" | sed 's/^/    /'
  sleep "$COOLDOWN"
}

# pair <name> "<extra env>" <prompt files...>: old path, then TF_VK_PREFILL_CHUNK, then compare.
pair() {
  name=$1; extra=$2; shift 2
  run "${name}_old" "$extra TF_VK_PREFILL_CHUNK=0" "$@"
  run "${name}_ck$CHUNK" "$extra TF_VK_PREFILL_CHUNK=$CHUNK" "$@"
  o=$(grep -E "logits_sha=|VK_CHAT_IDS" "$OUT/${name}_old.log" | sed -E 's/.*(logits_sha=[0-9a-f]+).*/\1/')
  n=$(grep -E "logits_sha=|VK_CHAT_IDS" "$OUT/${name}_ck$CHUNK.log" | sed -E 's/.*(logits_sha=[0-9a-f]+).*/\1/')
  if [ -n "$o" ] && [ "$o" = "$n" ]; then echo "MATCH $name (ids + logits_sha identical)"; else echo "MISMATCH $name"; fi
}

pair p36 "" tfpc_p36.json
pair p500 "" tfpc_p500.json
pair chat3 "" tfpc_t1.json tfpc_t2.json tfpc_t3.json
pair p500_nomtp "TF_VK_MTP=0" tfpc_p500.json
pair p500_bits3 "TF_VK_EXP_BITS=3" tfpc_p500.json
pair p500_bits2 "TF_VK_EXP_BITS=2" tfpc_p500.json

echo "SUMMARY (label prefill_tokens prefill_ms prefill_tps expert_loads decode)"
for f in "$OUT"/*.log; do
  grep -E "VK_CHAT_PROFILE" "$f" | sed -E "s|.*prefill_tokens=([0-9]+).*prefill_ms=([0-9]+) prefill_tps=([0-9.]+).*prefill_expert_loads=([0-9]+).*|$(basename "$f" .log) \1 \2 \3 \4|"
  grep -E "VK_CHAT_DONE" "$f" | sed -E 's/.*decode_ms=[0-9]+ \(([0-9.]+) tok\/s\).*/    decode \1 tok\/s/'
done
