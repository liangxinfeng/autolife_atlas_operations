"""Opt-in transfer extension. Position in degrees, average velocity in deg/s."""
from time import monotonic_ns

class TransferStream:
    def __init__(self, session, side, clock=monotonic_ns):
        if not session or side not in ('left','right'):
            raise ValueError("missing transfer owner")
        self.session, self.side, self.clock = session, side, clock
        self.seq, self.previous, self.stamp = 0, None, 0

    def attach(self, body, group, move):
        if group is not None and group != self.side+'_arm':
            raise ValueError("transfer owner and controlled arm disagree")
        stamp = self.clock()
        dt = stamp - self.stamp
        q = body[self.side+'_arm_target_joints_position'] + body['leg_waist_target_joints_position'][2:]
        rate = None
        if move and group == self.side+'_arm' and self.previous is not None and 0 < dt <= 50_000_000:
            rate = [(a-b)*1e9/dt for a,b in zip(q,self.previous)]
        self.seq += 1
        body['atlas_pv1'] = dict(owner=self.session, arm=self.side, seq=self.seq, ns=stamp,
                                 velocity=rate)
        self.previous, self.stamp = q, stamp

def accept_ticket(node, response):
    """Keep the normal position protocol when the service has no extension."""
    token = str(getattr(response, 'message', '')).rpartition(' atlas_pv1=')[2]
    node._atlas_pv_ticket = (token if len(token)==32 and
                             set(token) <= set('0123456789abcdef') else '')
    node._transfer_stream = None


def active_stream(node, side):
    if side not in ('left', 'right'):
        return None
    link = getattr(node,'_transfer_stream',None)
    ticket = getattr(node,'_atlas_pv_ticket','')
    if ticket and link is None:
        link = node._transfer_stream = TransferStream(ticket,side)
    if link is not None and link.side == side:
        return link
    return None
