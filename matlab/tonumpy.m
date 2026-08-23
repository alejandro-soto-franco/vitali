function A = tonumpy(X)
%TONUMPY  Convert a MATLAB numeric matrix to a numpy array.
%
%   A = TONUMPY(X) returns a numpy float64 array with the same shape and
%   the same entries as X.
%
%   MATLAB stores column-major and numpy reshapes row-major by default, so
%   the flatten and the reshape have to agree on the order. Passing X
%   straight to py.numpy.array is where this usually goes wrong: the entries
%   arrive transposed, silently, and every downstream result is wrong
%   without any error being raised.
%
%   See also FROMNUMPY.

    if ~isnumeric(X) || ~ismatrix(X)
        error("tonumpy:input", "X must be a numeric matrix.");
    end

    flat = py.numpy.array(double(X(:).'));
    A = py.numpy.reshape(flat, int64(size(X)), pyargs("order", "F"));
    A = py.numpy.ascontiguousarray(A);
end
