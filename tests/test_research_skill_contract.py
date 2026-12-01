"""Repository research skill routing and safety-contract smoke checks.

These are static checks, NOT agent behavior/effectiveness tests.
"""
from pathlib import Path
import re
import unittest

ROOT = Path(__file__).resolve().parents[1]
SKILL = ROOT / '.agents/skills/research-methodology/SKILL.md'


class ResearchSkillContractTests(unittest.TestCase):
    def test_skill_has_discoverable_metadata(self):
        data = SKILL.read_text(encoding='utf8')
        self.assertTrue(data.startswith('---\n'))
        self.assertIn('name: research-methodology', data)
        self.assertRegex(data, r'(?m)^description: Use when ')

    def test_skill_is_generic_not_old_topic_gate(self):
        data = SKILL.read_text(encoding='utf8')
        for obsolete in ('E19', 'CPSR', 'QGP', 'OPT-350M', 'packer/loader/kernel', 'RESEARCH_PLAN.md'):
            self.assertNotIn(obsolete, data, obsolete)
        self.assertIn('hypothesis', data.lower())
        self.assertIn('falsif', data.lower())

    def test_skill_treats_blocked_run_as_non_result(self):
        data = SKILL.read_text(encoding='utf8')
        for term in ('START_BLOCKED', 'NOT_RUN', 'SCIENTIFIC_NEGATIVE', 'INCONCLUSIVE'):
            self.assertIn(term, data)

    def test_skill_prohibits_automatic_resource_expansion(self):
        data = SKILL.read_text(encoding='utf8')
        self.assertIn('authorization', data.lower())
        self.assertIn('GPU', data)
        self.assertIn('never infer', data.lower())

    def test_skill_contains_data_role_and_information_boundary(self):
        data = SKILL.read_text(encoding='utf8')
        for term in ('fit', 'selection', 'held-out', 'information boundary', 'baseline'):
            self.assertIn(term, data.lower())

    def test_repository_agents_points_at_new_skill(self):
        data = (ROOT/'AGENTS.md').read_text(encoding='utf8')
        self.assertIn('.agents/skills/research-methodology/SKILL.md', data)
        self.assertNotIn('ternrefine-research', data)
        self.assertIn('ACTIVE_QUESTION.md', data)

    def test_legacy_prompts_no_longer_route_to_old_skill(self):
        for p in ['research-agent/CODEX_TASK_PROMPT.md','research-agent/AUTOMATION_PROMPT.md','README.md']:
            data = (ROOT/p).read_text(encoding='utf8')
            self.assertNotIn('ternrefine-research', data, p)

    def test_config_active_question_is_not_old_hypothesis(self):
        config = (ROOT/'research-agent/config.yaml').read_text(encoding='utf8')
        self.assertIn('goal_file: "research-agent/ACTIVE_QUESTION.md"', config)
        self.assertIn('max_gpu_minutes: 0', config)
        active = (ROOT/'research-agent/ACTIVE_QUESTION.md').read_text(encoding='utf8')
        self.assertIn('Q0-only', active)
        self.assertIn('historical', active.lower())

    def test_original_historical_skill_is_retired(self):
        self.assertFalse((ROOT/'.agents/skills/ternrefine-research/SKILL.md').exists())


if __name__ == '__main__':
    unittest.main()
