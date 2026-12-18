"""Read-only timing evidence for ordinary, non-fragmented ISO-BMFF MP4 files.

No decoding or timestamp replacement. Unsupported edit timelines return UNKNOWN.
Movie duration is not substituted for the selected video track duration.
"""
import struct
from pathlib import Path


def mp4_duration_metadata(path):
    try:
        with Path(path).open('rb') as f:
            def read(at, size):
                f.seek(at);data=f.read(size)
                if len(data)!=size:raise ValueError('Truncated MP4 box')
                return data
            box_count=0
            def boxes(start, end):
                nonlocal box_count
                result=[];pos=start
                while pos<end:
                    box_count+=1
                    if box_count>100000:raise ValueError('MP4 box budget exceeded')
                    if end-pos<8:raise ValueError('Incomplete MP4 box header')
                    size,kind=struct.unpack('>I4s',read(pos,8));header=8
                    if size==1:size=struct.unpack('>Q',read(pos+8,8))[0];header=16
                    if size==0:size=end-pos
                    if size<header or pos+size>end:raise ValueError('MP4 box outside parent')
                    result.append((kind,pos+header,pos+size));pos+=size
                return result
            def one(entries,kind):
                found=[x for x in entries if x[0]==kind]
                if len(found)!=1:raise ValueError('Missing/ambiguous '+kind.decode()+' box')
                return found[0]
            def children(box):return boxes(box[1],box[2])
            def full_header(box):
                p=box[1]
                if p+4>box[2]:raise ValueError('Truncated timing header')
                version=read(p,1)[0]
                if p+(20 if version==0 else 32)>box[2]:raise ValueError('Truncated timing values')
                if version==0:scale,duration=struct.unpack('>II',read(p+12,8))
                elif version==1:scale=struct.unpack('>I',read(p+20,4))[0];duration=struct.unpack('>Q',read(p+24,8))[0]
                else:raise ValueError('Unsupported timing header version')
                if not scale or duration in (0,2**32-1,2**64-1):raise ValueError('Unknown MP4 duration')
                return scale,duration
            roots=boxes(0,Path(path).stat().st_size)
            if any(x[0]==b'moof' for x in roots):raise ValueError('Fragmented MP4 requires explicit timeline support')
            movie=children(one(roots,b'moov'))
            if any(x[0]==b'mvex' for x in movie):raise ValueError('Fragmented MP4 timeline unsupported')
            mscale,mdur=full_header(one(movie,b'mvhd'))
            tracks=[]
            for track in [x for x in movie if x[0]==b'trak']:
                tc=children(track);media=children(one(tc,b'mdia'))
                handler=one(media,b'hdlr')
                if handler[1]+12>handler[2]:raise ValueError('Truncated handler')
                if read(handler[1]+8,4)==b'vide':tracks.append((tc,media))
            if len(tracks)!=1:raise ValueError('Require exactly one video track')
            tc,media=tracks[0];scale,duration=full_header(one(media,b'mdhd'))
            table=children(one(children(one(media,b'minf')),b'stbl'));stts=one(table,b'stts')
            if stts[1]+8>stts[2]:raise ValueError('Truncated sample timing header')
            entries=struct.unpack('>I',read(stts[1]+4,4))[0]
            if not 0<entries<=1000000 or stts[1]+8+8*entries>stts[2]:raise ValueError('Invalid sample timing table')
            samples=ticks=0
            for count,delta in struct.iter_unpack('>II',read(stts[1]+8,8*entries)):
                if not count or not delta:raise ValueError('Zero sample count/duration')
                samples+=count;ticks+=count*delta
            if ticks!=duration:raise ValueError('Media duration and sample timing disagree')
            selected=duration/scale;edit=None
            edits=[x for x in tc if x[0]==b'edts']
            if len(edits)>1:raise ValueError('Ambiguous multiple edit containers')
            if edits:
                elst=one(children(edits[0]),b'elst');p=elst[1]
                if p+8>elst[2]:raise ValueError('Truncated edit header')
                version=read(p,1)[0]
                n=struct.unpack('>I',read(p+4,4))[0]
                if n!=1:raise ValueError('Only one continuous video edit supported')
                if p+(20 if version==0 else 28)>elst[2]:raise ValueError('Truncated edit values')
                if version==0:segment,media_time,rate_i,rate_f=struct.unpack('>Iihh',read(p+8,12))
                elif version==1:segment,media_time,rate_i,rate_f=struct.unpack('>Qqhh',read(p+8,20))
                else:raise ValueError('Unsupported edit list version')
                if media_time<0 or (rate_i,rate_f)!=(1,0):raise ValueError('Empty edits or rate changes unsupported')
                if media_time!=0:raise ValueError('Nonzero edit start requires composition-timeline validation; unsupported')
                if media_time>=duration:raise ValueError('Edit starts outside media timeline')
                selected=segment/mscale
                if selected>duration/scale+max(1/scale,1/mscale):raise ValueError('Edit duration exceeds media duration')
                if selected<=0:raise ValueError('Invalid edited duration')
                edit={'duration_s':selected,'media_start_s':media_time/scale,'rate':1}
            return {'status':'AVAILABLE','source':'MP4 mdhd/stts and single continuous elst',
                    'video_duration_s':selected,'media_duration_s':duration/scale,
                    'movie_duration_s':mdur/mscale,'sample_count':samples,
                    'time_base_s':max(1/scale,1/mscale),'media_time_base_s':1/scale,'movie_time_base_s':1/mscale,'edit':edit,
                    'limitation':'Container-declared playback timing, cross-check against decoded timestamps/counts required.'}
    except (OSError,ValueError,struct.error,OverflowError) as exc:
        return {'status':'UNAVAILABLE','reason':str(exc)}
