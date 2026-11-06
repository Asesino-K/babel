"""Fixed concept maps act only after observation, without latent-color bypass."""
from dataclasses import dataclass
import numpy as np
from babel.perception import ObservationMask,observe


@dataclass(frozen=True)
class ConceptMap:
    mode: str = 'identity'
    boundaries: tuple = (1/3,2/3)
    centers: tuple = (1/6,.5,5/6)
    width: float = .15

    def __post_init__(self):
        if self.mode not in ('identity','hard','soft'): raise ValueError('unknown concept map')
        if len(self.boundaries)!=2 or not 0<self.boundaries[0]<self.boundaries[1]<1: raise ValueError('ordered internal boundaries required')
        if len(self.centers)!=3 or self.width<=0: raise ValueError('three centers and positive width required')

    def color(self,observed_color):
        if self.mode=='identity': return observed_color[:,None].copy()
        if self.mode=='hard': return np.eye(3)[np.digitize(observed_color,self.boundaries)]
        weights=np.exp(-((observed_color[:,None]-np.array(self.centers))**2)/(2*self.width**2))
        return weights/weights.sum(1,keepdims=True)


def representation(objects,mask=ObservationMask(),concept=ConceptMap()):
    """Missing attributes produce no features; color map never sees hidden color."""
    observation=observe(objects,mask)
    flags=[mask.color,mask.shape,mask.size,mask.texture]; pieces=[]; column=0
    for attribute,visible in enumerate(flags):
        if visible:
            values=observation[:,column]; column+=1
            pieces.append(concept.color(values) if attribute==0 else np.eye(3)[values.astype(int)])
    return np.concatenate(pieces,axis=1) if pieces else np.empty((len(objects),0))
