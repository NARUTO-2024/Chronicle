"""Training-forward prefix selection; source records and loaders stay complete."""


def complete_speech_before_limit(segments, token_limit):
    # No word/code alignment exists for TTS output. A response cut inside its
    # text has text CE on the retained prefix, but must not train its full future
    # waveform against incomplete text. No fabricated shortened waveform is used.
    return [segment for segment in segments
            if segment['text_token_positions']
            and max(segment['text_token_positions']) < token_limit]
