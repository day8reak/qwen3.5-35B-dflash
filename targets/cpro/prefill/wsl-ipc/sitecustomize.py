"""Use Linux abstract sockets for ATC's Python workers on DrvFS."""
import multiprocessing.connection as connection
import os

previous_address = connection.arbitrary_address

def worker_address(family):
    if family == "AF_UNIX":
        return b"\x00q35-" + os.urandom(18).hex().encode()
    return previous_address(family)

connection.arbitrary_address = worker_address
