%VITALI_DEMO  Geometric multi-resolution analysis and diffusion wavelets
%   from MATLAB, through vitali's Python interface.
%
%   Run pyenv once per machine before this script, pointing it at an
%   interpreter your MATLAB release supports and at which vitali is
%   installed:
%
%       pyenv(Version = "/path/to/python", ExecutionMode = "OutOfProcess");
%
%   Then:
%
%       addpath("matlab");
%       vitali_demo

vitali = py.importlib.import_module('vitali');
fprintf("vitali %s\n\n", string(py.getattr(vitali, '__version__')));

%% Geometric multi-resolution analysis on a 4-sphere in R^100.
% `datasets` is an object on the module rather than a submodule, so MATLAB
% reaches it through getattr. Dotted access reads `py.vitali.datasets` as a
% function call and errors.
datasets = py.getattr(vitali, 'datasets');
X = fromnumpy(datasets.d_sphere(int64(4000), int64(4), int64(100), int64(0)));
fprintf("point cloud: %d points, %d features\n", size(X, 1), size(X, 2));

tree = py.vitali.gmra(tonumpy(X), pyargs("min_leaf_size", int64(50)));

fprintf("nodes %d, depth %d\n", double(tree.num_nodes), double(tree.depth));
fprintf("median scaling dimension %g (true dimension 4)\n\n", ...
        double(tree.median_scaling_dimension()));

scales = cell(tree.reconstruct_all_scales(tonumpy(X)));
fprintf("relative reconstruction error by scale\n");
for j = 1:numel(scales)
    approx = fromnumpy(scales{j});
    err = norm(approx - X, "fro") / norm(X, "fro");
    fprintf("  scale %2d: %.3e\n", j, err);
end
fprintf("\n");

%% Diffusion wavelets on the circle.
T = fromnumpy(py.vitali.circle_diffusion(int64(256)));
dwt = py.vitali.diffusion_wavelets(tonumpy(T), pyargs("precision", 1e-10));

dims = double(py.array.array('d', dwt.scaling_dimensions()));
fprintf("diffusion wavelet scaling dimensions: %s\n", mat2str(dims));

levels = cell(dwt.scaling());
Phi1 = fromnumpy(levels{1}.ext_basis);
fprintf("Phi_1 is %d by %d, orthonormality residual %.2e\n", ...
        size(Phi1, 1), size(Phi1, 2), norm(Phi1' * Phi1 - eye(size(Phi1, 2)), "fro"));
