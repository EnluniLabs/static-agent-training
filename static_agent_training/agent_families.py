"""Selectable research agents; historical artifacts remain on disk."""
ACTIVE=('agent-z','agent-z-plus','agent-s','agent-s-plus','agent-s-bridge','agent-j','agent-j-bridge')
TRAINING=tuple(x+'-training' for x in ACTIVE)
