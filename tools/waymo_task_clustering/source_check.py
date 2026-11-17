"""Fail clearly if the server's selection rules differ from the checked source."""
import re,hashlib,json
from pathlib import Path

SIGNATURES=['float relative_distance_2d(','bool should_control_agent(','static int resolve_agent_controller(','void set_active_agents(','void set_means(']
CONSTANTS=['CONTROL_VEHICLES','CONTROL_AGENTS','CONTROL_MIXED_PLAY','CONTROLLER_STATIC','CONTROLLER_POLICY','CONTROLLER_REPLAY','CONTROLLER_IDM','CONTROLLER_CORRIDOR_IDM','INIT_ALL_VALID','INIT_ONLY_CONTROLLABLE_AGENTS','VEHICLE','PEDESTRIAN','CYCLIST','MIN_DISTANCE_TO_GOAL']
def contract(path):
    text=Path(path).read_text(encoding='utf-8');result={}
    for signature in SIGNATURES:
        start=text.index(signature);brace=text.index('{',start);depth=1;end=brace+1
        while depth:depth+=(text[end]=='{')-(text[end]=='}');end+=1
        code=re.sub(r'/\*.*?\*/|//[^\n]*','',text[start:end],flags=re.S);code=re.sub(r'\s+','',code)
        result[signature]=hashlib.sha256(code.encode()).hexdigest()
    for name in CONSTANTS:
        match=re.search(r'^\s*#define\s+'+name+r'\s+([^\s/]+)',text,re.M)
        if not match:raise ValueError('Missing constant '+name)
        result[name]=match.group(1)
    return result

def check(path):
    reference=json.loads((Path(__file__).parent/'source_contract.json').read_text(encoding='utf-8'))
    try:actual=contract(path)
    except (ValueError,OSError) as e:return dict(pass_check=False,source=str(path),error=str(e))
    differences=[key for key in reference if reference[key]!=actual.get(key)]
    return dict(pass_check=not differences,source=str(Path(path).resolve()),different_rules=differences,reference_commit='cd822956a9cf831d624084be5c59f311abda6e7e',scope='Normalized source-function/constant agreement; compiled cap is checked separately. This does not prove binary source identity.')
