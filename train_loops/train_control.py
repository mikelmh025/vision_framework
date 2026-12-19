"""Load optional training dependencies only for the requested loop."""


def train_control(train_package, loop_type):
    if loop_type == 'default':
        from train_loops.default import train_epoch_default as train_epoch
    elif loop_type == 'peer':
        from train_loops.peer import train_epoch_peer as train_epoch
    elif loop_type == 'drops':
        from train_loops.drops import train_epoch_drops as train_epoch
    else:
        raise ValueError(f'Unknown training loop {loop_type!r}.')
    return train_epoch(train_package)
