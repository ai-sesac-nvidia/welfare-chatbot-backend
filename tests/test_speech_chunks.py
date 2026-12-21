import unittest

from tts_worker.worker import normalize_korean_tts, speech_chunks


class SpeechChunkTests(unittest.TestCase):
    def test_long_eligibility_clause_and_payment_are_both_synthesized(self):
        text = ('2026 년 기준 소득인정액이 단독가구 140 만원 이하이면 '
                '매월 349,700 원을 받을 수 있습니다.')
        self.assertEqual(list(speech_chunks(text)), [
            '이천이십육년 기준 소득인정액이 단독가구 백사십만원 이하이면.',
            '매월 삼십사만구천칠백원을 받을 수 있습니다.',
        ])

    def test_following_instruction_is_intact(self):
        text = '정확한 지원 여부와 기준은 주소지 주민센터나 129 심사로 최종 확인해 주세요.'
        self.assertEqual(list(speech_chunks(text)), [text.replace('129', '일 이 구')])

    def test_short_statement_stays_together(self):
        text = '무릎 수술이시라면요, 최대 120만원 지원 받을 수 있어요.'
        self.assertEqual(list(speech_chunks(text)), [text.replace('120', '백이십')])

    def test_phone_codes_are_not_substituted_inside_amounts(self):
        self.assertEqual(normalize_korean_tts('129,000 원과 120 만원, 129번'),
                         '십이만구천원과 백이십만원, 일 이 구번.')

    def test_pause_before_final_words_does_not_cut_them_off(self):
        import numpy as np
        from tts_worker.worker import stream_pcm

        class Model:
            sample_rate = 48000

            def generate_with_prompt_cache_streaming(self, **kwargs):
                for level in [0.1] * 4 + [0] * 3 + [0.2] * 12:
                    yield Sample(level), None, None

        class Sample:
            def __init__(self, level):
                self.level = level

            def reshape(self, size):
                return self

            def float(self):
                return self

            def cpu(self):
                return self

            def numpy(self):
                return np.full(10, self.level)

        frames = list(stream_pcm(Model(), None, ['매월 삼십사만구천칠백원을 받을 수 있습니다.']))
        self.assertEqual(len(frames), 19)
        self.assertTrue(any(frames[-1]))
