# A synthesised utterance as audio.

builtin_interfaces/Time start   # when playback started
string text                     # what sounds now: the sentence, or one of its parts (a long one sounds in parts)
string utterance                # the whole sentence (/cognitus/utterance's text): its question, model and latency
bool last                       # ``text`` is the sentence's last part
string kind
string[] refs
string wav_path                 # file the audio was written to (empty when not kept)
float32 duration_s
