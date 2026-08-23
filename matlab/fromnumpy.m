function X = fromnumpy(A)
%FROMNUMPY  Convert a numpy array to a MATLAB double matrix.
%
%   X = FROMNUMPY(A) returns a MATLAB double array with the same shape and
%   the same entries as the numpy array A. One- and two-dimensional arrays
%   are supported.
%
%   The array is ravelled in column-major order before it crosses, so the
%   reshape on this side agrees with it.
%
%   See also TONUMPY.

    shape = double(py.array.array('d', A.shape));
    flat = double(py.array.array('d', py.numpy.ravel(A, 'F')));

    if isscalar(shape)
        X = reshape(flat, [shape 1]);
    else
        X = reshape(flat, shape);
    end
end
