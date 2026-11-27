"""The wake phrase, the conversation window and the kind of sentence heard."""

from cognitus_cognition.conversation import WAKE_REPLIES, Conversation, is_scene_question, pick, split_wake

LABELS = ["cup", "table", "chair", "coffee machine"]


def test_the_wake_phrase_is_found_as_speech_recognition_spells_it():
    for heard in ("Hey Kogi", "Hey, Kogi!", "hey cogi", "Kogi.", "Hey Coggy", "Heykogi", "Hey corgi.", "Okay, kogie",
                  "very kogi", "Hey COGNITUS", "very cognitive", "and cognitively.", "Hi Kognitus", "then Kogi"):
        assert split_wake(heard) == (True, ""), heard
    assert split_wake("Hey Kogi, what is on the table?") == (True, "what is on the table")
    assert split_wake("I think cognitus is nice")[0] is False      # the name later in a sentence is not a call
    assert split_wake("hey there")[0] is False
    for ordinary in ("cookie for you", "a corgi was here", "the corgi is cute", "foggy today", "then cookie"):
        assert split_wake(ordinary)[0] is False, ordinary           # a word like the name, without "hey"


def test_wake_replies_vary():
    assert pick(WAKE_REPLIES, WAKE_REPLIES[0]) != WAKE_REPLIES[0]


def test_nothing_is_answered_before_the_wake_phrase_and_after_the_window():
    talk = Conversation(window_s=20.0)
    assert talk.hear("is there a cup?", 1.0, LABELS) == []
    assert talk.hear("Hey Kogi", 2.0, LABELS) == [("wake", "")]
    assert talk.hear("is there a cup?", 5.0, LABELS) == [("question", "is there a cup?")]
    assert talk.hear("how are you today?", 10.0, LABELS) == [("chat", "how are you today?")]
    assert talk.hear("where is the chair?", 40.0, LABELS) == []     # the window has closed


def test_a_goodbye_ends_the_conversation_and_speaking_keeps_it_open():
    talk = Conversation(window_s=20.0)
    assert talk.hear("Hey Kogi, what do you see?", 0.0, LABELS) == [("wake", ""), ("question", "what do you see")]
    talk.keep(30.0, 2.0)                                             # a long answer, begun while it was open
    assert talk.hear("thanks, bye", 45.0, LABELS) == [("goodbye", "thanks, bye")]
    assert talk.hear("is there a cup?", 46.0, LABELS) == []


def test_the_robot_s_own_comment_after_a_conversation_closed_does_not_open_it_again():
    talk = Conversation(window_s=20.0)
    talk.hear("Hey Kogi, what do you see?", 0.0, LABELS)
    talk.keep(70.0, 65.0)                                            # a narration begun long after it closed
    assert not talk.is_open(71.0) and talk.hear("is there a cup?", 75.0, LABELS) == []


def test_questions_about_the_surroundings_are_told_from_small_talk():
    for question in ("what is on the table?", "is there a coffee machine?", "where did you see the cups?",
                     "how far is the chair?", "what do you see?", "how many things are around you?"):
        assert is_scene_question(question, LABELS), question
    for chat in ("how are you?", "what is your name?", "nice to see you", "tell me a joke", "who made you?"):
        assert not is_scene_question(chat, LABELS), chat


def test_stop_and_requests_to_move_are_told_apart_from_questions():
    from cognitus_cognition.conversation import is_motion_request, is_stop
    talk = Conversation()
    assert [a for a, _ in talk.hear("Hey Kogi, stop!", 0.0)] == ["wake", "stop"]
    assert talk.hear("please come closer to the chair", 1.0) == [("move", "please come closer to the chair")]
    assert talk.hear("can you turn toward the table", 2.0)[0][0] == "move"
    for question in ("where did you go?", "what is next to the door?", "is there a back door?"):
        assert not is_motion_request(question)
    assert is_motion_request("Go to the kitchen table") and is_motion_request("back off a bit")
    assert all(is_motion_request(s) for s in ("explore the house", "please look around", "return to where you started",
                                              "turn around"))
    assert not is_motion_request("what do you see when you look around?")
    assert is_stop("no no stop moving")
    assert is_stop("is there a bus stop sign?")          # any "stop" stops: the safe side of a misunderstanding


def test_a_sentence_finished_inside_the_window_is_addressed_however_late_its_decoding_arrives():
    c = Conversation(window_s=20.0)
    assert c.address("Hey Kogi", 100.0) == (True, "")
    assert c.address("what do you see?", 125.0) == (False, None)                   # finished after the window
    c.address("Hey Kogi", 200.0)
    assert c.address("what do you see?", 223.0, said_at=218.0) == (False, "what do you see?")   # it was in time
