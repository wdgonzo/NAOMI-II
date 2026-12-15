"""Compact, signed USVS features for sentence neighbors of an ambiguous token."""
from functools import lru_cache


class PassageAxes:
    def __init__(self,usvs):
        self.usvs=usvs

    @lru_cache(maxsize=65536)
    def axes(self,senses):
        values={}
        for rank,sense in enumerate(senses[:3]):
            for name,value in self.usvs.sense_signature(sense).items():
                values[name]=values.get(name,0.)+value/(rank+1)
        return tuple(('+' if v>0 else '-')+name for name,v in
                     sorted(values.items(),key=lambda x:-abs(x[1]))[:5] if v)

    def features(self,nodes,index,parents):
        from .context_senses import feature_id
        target=nodes[index]
        labels=[]
        for i,node in enumerate(nodes):
            if node is target or not node.senses or node.senses[0].startswith('fn.'):
                continue
            roles=[]
            if abs(index-i)<=3:
                roles.append('left' if i<index else 'right')
            if node is parents.get(id(target)):
                roles.append('parent')
            if target is parents.get(id(node)):
                roles.append('child:'+node.rel)
            for axis in self.axes(tuple(node.senses)):
                for role in roles:
                    labels.append(feature_id('ctx-axis:'+role+':'+axis))
        return labels
