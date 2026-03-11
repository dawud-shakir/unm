import numpy as np

def print_matrix(matrix: np.ndarray, **kwargs):
    """Pretty-print a NumPy matrix with custom formatting.

    Keyword arguments control the Python format string used for each element.
    The format specifier has the general form:

        [[fill]align][width][.precision][type]

    * ``fill``: alignment fill character (default is a space).  If provided it
      precedes the alignment character.
    * ``align``: one of ``<`` (left), ``>`` (right), or ``^`` (center).
    * ``width`` / ``w``: minimum field width in characters.
    * ``precision`` / ``p``: number of digits after the decimal point (default 2).
    * ``type`` / ``dt`` or ``format``: conversion type, e.g. ``e`` for exponential notation, ``f``
      for fixed-point, ``d`` for integer, ``s`` for string. If not provided, the dtype of matrix will 
      be used.

    Additional keys:
      - ``title`` or ``t``: when present, print this string before the matrix.

    Examples
    --------
    >>> print_matrix(np.array([[1.23, 4.56], [7.89, 0.12]]), width='6', precision=1)

    Parameters
    ----------
    matrix : np.ndarray
        The 2-D array to print.
    **kwargs
        Formatting options described above.
    """
    M = np.atleast_2d(matrix.copy())

    fill = kwargs.get('fill', "")
    align = kwargs.get('align', "")
    width = kwargs.get('width', kwargs.get('w', ""))
    width = "" if width is None else str(width)
    if not width and M.size:
        min_str = str(int(np.floor(np.min(M))))
        max_str = str(int(np.ceil(np.max(M))))
        width = str(max(len(min_str), len(max_str)))

    
    precision = kwargs.get('precision', kwargs.get('p', "2"))
    precision = "" if precision is None else str(precision)
    

    if 'type' in kwargs or 'format' in kwargs or 'dt' in kwargs:
        type = kwargs.get('type', kwargs.get('format', kwargs.get('dt')))
    else:
        # map numpy dtype kinds to Python format codes
        fmt_for_kind = {
            'i': 'd',    # signed integer → decimal
            'b': 'd',    # bool
            'u': 'd',    # unsigned integer → decimal
            'f': 'f',    # float → fixed‑point
            'c': 's',    # complex → string
            'S': 's',    # bytes → string
            'O': 's',    # object → string
        }
        type = fmt_for_kind.get(M.dtype.kind, '')   # default: no formatting
    
    # integer formats do not support a precision specifier; drop it if present.
    int_types = set('diouxXb')
    if type in int_types:
        fmt_str = fill + align + width + type
        M = np.array(M, np.int64)
    else:
        fmt_str = fill + align + width + "." + precision + type

    if 'title' in kwargs or 't' in kwargs:
        print(f"{kwargs.get('title', kwargs.get('t'))}")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            # [[fill]align][width][.precision][type]
            # fill: alignment fill character (default=space)
            # align: <=right, ^=center, >=left
            # width: minimum number of characters
            
            print(f"{M[i, j]:{fmt_str}}", end=" ")
        print()
    print()