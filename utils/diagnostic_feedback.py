"""Bound compiler/test diagnostics in prompts while retaining raw evidence."""
import hashlib
import re


def bounded_diagnostic(text,limit=12000):
    if not isinstance(text,str) or len(text)<=limit:return text
    if limit<1024:raise ValueError('Diagnostic limit must allow useful error context')
    digest=hashlib.sha256(text.encode()).hexdigest()
    header=f'[Diagnostic abbreviated: {len(text)} characters; sha256={digest}; full output archived locally.]\n'
    head=text[:limit//4];tail=text[-limit//4:]
    budget=limit-len(header)-len(head)-len(tail)-100
    important=[]
    for line in text.splitlines():
        if re.search(r'error|failed|exception|outofmemory|resource|unsupported|invalid',line,re.I):
            excerpt=line if len(line)<=480 else line[:240]+' ... '+line[-235:]
            if sum(len(x)+1 for x in important)+len(excerpt)>budget:break
            important.append(excerpt)
    return (header+head+'\n[... selected diagnostic lines ...]\n'+'\n'.join(important)+'\n[... diagnostic tail ...]\n'+tail)[:limit]
