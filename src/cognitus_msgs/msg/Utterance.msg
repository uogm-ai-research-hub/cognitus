# Something the robot decided to say, and why.

builtin_interfaces/Time stamp
string kind          # greeting | overview | narration | answer | introduction | onboarding | reply | chat
string text
string question      # the question answered, for kind == answer
string[] refs        # names of the objects the sentence is about, e.g. ["cup#1", "dining table#1"]
float32 latency_s    # time the language model took to produce the text
string model         # language model that produced it
