import unicodedata

def normalize(value):
    return ' '.join(unicodedata.normalize('NFKC',value).casefold().split())


def normalized_pair_value(value):
    if isinstance(value,str):
        return normalize(value)
    if isinstance(value,list):
        return tuple(map(normalize,value))
    return value


def grade(question, response):
    if response is None:
        return dict(correct=False,valid=False,status='missing')
    if response.get('error_status'):
        return dict(correct=False,valid=False,status='call_error')
    answer = response.get('parsed_answer')
    expected = question['answer']
    kind = question['answer_type']
    if isinstance(answer,str) and normalize(answer)=='abstain':
        return dict(correct=False,valid=True,status='abstain')
    good = False
    valid = False
    extra = {}
    if kind in {'multiple_choice','object_identity'}:
        options = {normalize(x) for x in question['answer_options']}
        valid = isinstance(answer,str) and bool(normalize(answer)) and (not options or normalize(answer) in options)
        good = valid and normalize(answer)==normalize(expected)
    elif kind in {'ordered_list','unordered_set'}:
        valid = type(answer) is list and all(isinstance(x,str) and normalize(x) for x in answer)
        if valid:
            answer = list(map(normalize,answer))
            expected = list(map(normalize,expected))
            valid = len(set(answer))==len(answer)
            options = {normalize(x) for x in question['answer_options']}
            valid = valid and (not options or set(answer)<=options)
        if valid and kind=='ordered_list':
            valid = len(answer)==len(expected) and set(answer)==set(expected)
            if valid:
                pos = {x:i for i,x in enumerate(answer)}
                right = sum(pos[a]<pos[b] for i,a in enumerate(expected) for b in expected[i+1:])
                n = len(expected)*(len(expected)-1)//2
                extra = dict(pairwise_order_accuracy=right/n if n else 1.,kendall_tau=2*right/n-1 if n else 1.)
        if valid:
            good = answer==expected if kind=='ordered_list' else set(answer)==set(expected)
    elif kind=='boolean':
        valid = type(answer) is bool
        good = valid and answer==expected
    elif kind=='integer':
        valid = type(answer) is int
        good = valid and answer==expected
    elif kind=='numeric':
        valid = (isinstance(answer,dict) and answer.keys()=={'value','unit'} and answer['unit']==question['unit']
                 and type(answer['value']) in (int,float) and math.isfinite(answer['value']))
        good = valid and abs(answer['value']-expected)<=question['tolerance']
    return dict(correct=good,valid=valid,status='correct' if good else 'wrong' if valid else 'invalid_response',**extra)
