"""Bind optional branch-arrival slack to the output node's real stop tolerance."""
import math
from pathlib import Path

from .intent_core import IntentConfig


def _unavailable(reason):
    return ({'continuous_arrival_stop_slack_m': 0.}, {},
            dict(enabled=False, reason=reason))


def arrival_overrides_for_profile(profile):
    """Validate a parsed flat ROS profile and return the paired node contract."""
    if not isinstance(profile, dict):
        return _unavailable('unsupported_profile_structure')
    for name, node in profile.items():
        # Existing profiles contain flat node names. Absolute names,
        # namespace nesting and wildcards require ROS matching semantics.
        if (not isinstance(name, str) or '/' in name or '*' in name
                or not isinstance(node, dict) or set(node) != {'ros__parameters'}
                or not isinstance(node['ros__parameters'], dict)):
            return _unavailable('unsupported_profile_structure')
    output = profile.get('navi_intent_output', {}).get('ros__parameters', {})
    value = output.get('goal_tolerance_m', IntentConfig().goal_tolerance_m)
    try:
        if type(value) not in (int, float) or not math.isfinite(value) or value <= 0.:
            return _unavailable('invalid_output_goal_tolerance')
        value = float(value)
    except (OverflowError, ValueError):
        return _unavailable('invalid_output_goal_tolerance')
    return ({'continuous_arrival_stop_slack_m': value},
            {'goal_tolerance_m': value},
            dict(enabled=True, reason=('profile_goal_tolerance' if 'goal_tolerance_m' in output
                                      else 'output_default_goal_tolerance'),
                 goal_tolerance_m=value))


def arrival_node_overrides(params_file):
    """Read the supported flat ROS profile once; unsupported forms keep old routes.

    The ordinary parameter file still reaches both nodes. This helper does not
    emulate ROS namespace/wildcard merging: if that would be necessary, it only
    disables the optional arrival-region endpoint choice and leaves output
    parameters untouched. Missing output tolerance uses the output class's own
    default rather than a second copied constant.
    """
    try:
        import yaml
    except ImportError:
        return _unavailable('yaml_parser_unavailable')
    try:
        class UniqueSafeLoader(yaml.SafeLoader):
            pass

        def unique_mapping(loader, node, deep=False):
            result = {}
            for key_node, value_node in node.value:
                key = loader.construct_object(key_node, deep=deep)
                if key in result:
                    raise ValueError('duplicate profile key')
                result[key] = loader.construct_object(value_node, deep=deep)
            return result

        UniqueSafeLoader.add_constructor(
            yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, unique_mapping)
        profile = yaml.load(Path(params_file).read_text(encoding='utf-8'), Loader=UniqueSafeLoader)
        return arrival_overrides_for_profile(profile)
    except (OSError, ValueError, TypeError, OverflowError, yaml.YAMLError):
        return _unavailable('profile_contract_unavailable')


__all__ = ['arrival_node_overrides', 'arrival_overrides_for_profile']
