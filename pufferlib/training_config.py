"""Load a self-contained training INI and inspect its registered command-line controls."""
import argparse
import ast
import configparser
import json
from pathlib import Path


PPO_FLOAT_FIELDS = {
    'learning_rate', 'gamma', 'gae_lambda', 'clip_coef', 'vf_coef', 'vf_clip_coef',
    'max_grad_norm', 'ent_coef', 'adam_beta1', 'adam_beta2', 'adam_eps',
    'vtrace_rho_clip', 'vtrace_c_clip', 'prio_alpha', 'prio_beta0',
}


def value(text):
    try:
        return ast.literal_eval(text)
    except (ValueError, SyntaxError):
        try:
            return json.loads(text)
        except (ValueError, TypeError):
            return text


def boolean(text):
    if isinstance(text, bool):
        return text
    if str(text).lower() in ('true', '1', 'yes', 'on'):
        return True
    if str(text).lower() in ('false', '0', 'no', 'off'):
        return False
    raise argparse.ArgumentTypeError('布尔值请使用 true 或 false')


def parameter_type(default):
    def parse(text):
        if isinstance(default, bool):
            return boolean(text)
        if isinstance(default, str):
            parsed = value(text)
            if parsed is None:
                return None
            if default == 'auto' and isinstance(parsed, int) and not isinstance(parsed, bool):
                return parsed
            return parsed if isinstance(parsed, str) else text
        parsed = value(text)
        if parsed is None or parsed == 'auto':
            return parsed
        if default is None:
            return parsed
        if isinstance(default, (int, float)):
            if isinstance(parsed, bool) or not isinstance(parsed, (int, float)):
                raise argparse.ArgumentTypeError('此参数需要数值')
            if isinstance(default, int) and not isinstance(parsed, int):
                raise argparse.ArgumentTypeError('此参数需要整数')
            return type(default)(parsed)
        if not isinstance(parsed, type(default)):
            raise argparse.ArgumentTypeError(f'此参数需要 {type(default).__name__}')
        return parsed
    return parse


def read_file(path):
    path = Path(path).expanduser().resolve()
    if not path.is_file():
        raise ValueError(f'配置文件不存在：{path}')
    config = configparser.ConfigParser(interpolation=None)
    config.read(path, encoding='utf-8')
    notes, section, comments = {}, None, []
    for line in path.read_text(encoding='utf-8').splitlines():
        stripped = line.strip()
        if stripped.startswith('['):
            section = stripped[1:-1]
            comments = []
        elif stripped.startswith((';', '#')):
            comments.append(stripped[1:].strip())
        elif '=' in stripped:
            key = stripped.split('=', 1)[0].strip()
            notes[(section, key)] = ' '.join(comments)
            comments = []
        elif not stripped:
            comments = []
    return config, notes


def select_profile(config, notes, agent):
    overrides = []
    for section in list(config.sections()):
        if section.startswith(('ppo.', 'fastdsac.')):
            owner, target = section.split('.', 1)
            if target not in ('cli', 'base', 'train', 'env', 'vec', 'eval', 'policy', 'rnn'):
                raise ValueError(f'未知算法配置分组：{section}')
            if owner == agent:
                overrides.append((section, target, dict(config[section])))
            config.remove_section(section)
    for source, target, settings in overrides:
        if not config.has_section(target):
            config.add_section(target)
        for key, setting in settings.items():
            config[target][key] = setting
            notes[(target, key)] = notes.get((source, key)) or notes.get((target, key), '')
    return config


def apply_cli_defaults(parser, config, notes):
    if not config.has_section('cli'):
        return
    for key, raw in config['cli'].items():
        option = '--' + key.replace('_', '-')
        action = parser._option_string_actions.get(option)
        if action is None:
            raise ValueError(f'配置中的 CLI 参数未注册：{key}')
        default = value(raw)
        if isinstance(action, (argparse._StoreTrueAction, argparse._StoreFalseAction)):
            flags = action.option_strings[:]
            help_text = action.help
            parser._remove_action(action)
            for group in parser._action_groups:
                if action in group._group_actions:
                    group._group_actions.remove(action)
            for flag in flags:
                parser._option_string_actions.pop(flag, None)
            parser.add_argument(*flags, dest=action.dest, type=boolean, nargs='?', const=True,
                                default=default, help=notes.get(('cli', key)) or help_text)
        else:
            parser.set_defaults(**{action.dest: default})
            if notes.get(('cli', key)):
                action.help = notes[('cli', key)]


def list_parameters(parser, parsed, agent, query):
    rows = []
    for action in parser._actions:
        if not action.option_strings or action.dest in ('help', 'list_params', 'show_config'):
            continue
        flag = next((s for s in action.option_strings if s.startswith('--')), action.option_strings[0])
        if agent == 'ppo' and flag.startswith(('--fastdsac-', '--fastdsac.')):
            continue
        default = parsed.get(action.dest, action.default)
        if default is argparse.SUPPRESS:
            default = None
        help_text = action.help or ''
        if action.choices:
            help_text += ' 可选：' + ', '.join(map(str, action.choices))
        if query and query.lower() not in (flag + ' ' + help_text).lower():
            continue
        kind = ('bool' if isinstance(default, bool) else type(default).__name__)
        rows.append((flag, kind, json.dumps(default, ensure_ascii=False), help_text))
    print(f'算法：{agent}；参数：{len(rows)} 项。命令行值覆盖配置文件。')
    print('参数\t类型\t当前默认值\t用途／范围')
    for row in rows:
        print('\t'.join(row))


def print_configuration(config):
    # The existing algorithm resolver owns all mappings, restrictions and conflict checks.
    snapshot = {key: val for key, val in config.items()
                if not key.startswith('_') and key not in ('list_params', 'show_config')}
    if config['agent'] == 'fastdsac':
        from dataclasses import asdict
        from pufferlib.fast_dsac.train import _configuration
        from pufferlib.fast_dsac.settings import INACTIVE_NATIVE
        native, resolved, _, _ = _configuration('puffer_drive', config)
        derived = {'total_timesteps', 'save_interval', 'eval_interval', 'render_interval'}
        snapshot['fastdsac'] = {key: val for key, val in asdict(native).items()
                                if key not in INACTIVE_NATIVE | derived}
        snapshot['fastdsac_per'] = {key: val for key, val in resolved['fastdsac_replay_spec'].items()
                                    if key != 'priority'}
        snapshot['fastdsac_platform_projection'] = resolved['fastdsac_platform_projection']
    print(json.dumps(snapshot, indent=2, ensure_ascii=False))
