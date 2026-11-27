# cognitus_voice

Offline speech for COGNITUS (package version 1.0.0).

- **`tts`** (`tts_node`): `/cognitus/utterance` → Piper speech
  (`en_US-ryan-medium` by default) with a configurable robot effect (`none`,
  `subtle`, `classic`), played on the speaker or saved to a folder; publishes
  `/cognitus/speaking`, `/cognitus/speech_audio` (the robot's speech) and
  `/cognitus/speaker/sounding` (whatever the loudspeaker plays, for speech
  recognition). Synthesis runs one
  sentence ahead of playback, so no silence of synthesis falls inside a reply.
  Sentences in fixed words (acknowledgements, the introduction, onboarding)
  are synthesised once and kept (`speech_cache_mb`); the wake and goodbye
  replies are prepared while idle after start.
- **`stt`** (`stt_node`): microphone (voice-activity detection) or WAV paths
  on `/cognitus/question_audio` → faster-whisper (`small.en`, on the GPU), biased towards
  common indoor object names → `/cognitus/question`; publishes
  `/cognitus/person_speaking`; microphone sentences go to `/cognitus/heard` (the brain listens for
  "Hey Kogi"), a simulated person's questions to `/cognitus/question`. The
  full decoding (beam search with the object names) runs while a conversation
  is open (`/cognitus/conversation`), while onboarding asks
  (`/cognitus/onboarding/state`) and for simulated questions; otherwise an
  utterance is decoded lightly for the wake phrase first, and fully only when
  it is there. Asleep, that light decoding looks for the wake phrase alone ("Hey Kogi" wakes the robot) and nothing
  else heard is kept or logged. Utterances waiting longer than 10 s are dropped.
- "stop" is heard twice over while the robot may move: in every transcript, and by a small model on the stream
  (`wakeword.py`, `stop_model`: our classifier in `models/wakeword/stop.onnx` on openWakeWord's runtime and feature
  models, 80 ms frames, CPU only), which stops the wheels as the word ends. With the microphone echo-cancelled
  (`scripts/run_stack.sh` loads PulseAudio's WebRTC canceller and sets `COGNITUS_ECHO_CANCELLED=1`) the robot also
  listens while it speaks: the wake phrase or "stop" over its voice cuts its sentence (`/cognitus/speech/stop`,
  which the speech node and the brain obey) and is taken as said; anything else over its voice is not.

Recognition (`recognizers.py`): faster-whisper `small.en`, float16 on the GPU (`model`, `device`, `compute_type`),
chosen by a speech-recognition trial on the robot. Each utterance goes through WebRTC noise
suppression and automatic gain first (`cleaner.py`, `noise_suppression: 2`, `auto_gain_dbfs: 6`), which learns the
noise from the second of room the detector keeps before the utterance: chosen by the same trial (household noises
added to a speaker's recording).

Speech comes from the official Piper binary (rhasspy/piper `2023.11.14-2`),
one persistent process per voice, so every sentence costs synthesis time only.
The binary is taken from `$COGNITUS_PIPER_BIN` (set in the x86 image) or from
`bin/piper` next to the voice (`models/piper/bin/piper` on the robot, where
the installer unpacks `piper_linux_aarch64.tar.gz`); the Python `piper-tts`
package is not used.

Listening: a voice-activity detector (`vad.py`) measures each 50 ms block in
the speech band (100–4000 Hz) and counts it as speech when it stands
`vad_margin_db` above the noise floor it tracks, so the same settings work on
a quiet USB microphone and a loud one. Without echo cancellation, listening pauses while the robot speaks
and for `echo_guard_s` after it, so the robot never answers itself; with it, only the wake phrase or "stop" heard over
the robot's voice is taken.

Sound devices: playback and capture use the default device (`output_device` /
`input_device` select another one by sounddevice name or index). On the robot
that is PulseAudio, and `scripts/run_stack.sh` pins it to the screen's speakers (HDMI) and the USB
microphone (`PULSE_SINK` / `PULSE_SOURCE`; override with `COGNITUS_AUDIO_SINK`
/ `COGNITUS_AUDIO_SOURCE`), through PulseAudio's WebRTC echo canceller between the two (`kogi_speaker_ec`,
`kogi_mic_ec`) when both are there. If the canceller goes while the stack runs (its module unloads with the sound
server or with either device), both nodes fall back to the devices it wrapped (`pulse.py`:
`COGNITUS_SPEAKER_MASTER`, `COGNITUS_MIC_MASTER`), without echo cancellation.

Parameters: [`config/voice.yaml`](config/voice.yaml); the launch files set the
voice and recogniser model paths from `models_dir`. Models are fetched by
`scripts/download_models.sh`.
