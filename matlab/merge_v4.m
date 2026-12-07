function merge_v4()
% MERGE_V4  Builds ../results_v4m: the v3 results of E1-E5 with the BEB
% entries (method 6, certificate, gap, reference, E5 runs) replaced by the
% main v4 run (ridge scale 1e-12, LSR-ALS-F start). All other methods are
% unchanged. The instances are regenerated to recompute the BEB metrics.
% Then: make_outputs('results_v4m') writes figs_v4m and tables_v4m.
here = fileparts(mfilename('fullpath')); addpath(here);
R3 = fullfile(here,'..','results'); R4 = fullfile(here,'..','results_v4');
out = fullfile(here,'..','results_v4m'); if ~exist(out,'dir'), mkdir(out); end
copyfile(fullfile(R3,'info.mat'),out); copyfile(fullfile(R3,'E4.mat'),out);

%% E1
O = load(fullfile(R3,'E1.mat')); N = load(fullfile(R4,'B1.mat')); R = O.R; a = O.a;
n = numel(R)/numel(a);
for i = 1:numel(R)
    s = ceil(i/n); rng(7e6+1000*i,'twister');
    [A,M,x] = eight(); B = A*(M.*x')' + a(s)*(2*rand(101,8)-1);
    R(i) = upd(R(i),N.R(i),A,B,M,x);
end
save(fullfile(out,'E1.mat'),'R','a');

%% E2
O = load(fullfile(R3,'E2.mat')); N = load(fullfile(R4,'B2.mat')); R = O.R; Sn = O.Sn;
n = numel(R)/size(Sn,1);
for i = 1:numel(R)
    s = ceil(i/n); [A,B,M,x] = synth(Sn(s,2:end),8e6+1000*i);
    R(i) = upd(R(i),N.R(i),A,B,M,x);
end
save(fullfile(out,'E2.mat'),'R','Sn');

%% E3
O = load(fullfile(R3,'E3.mat')); N = load(fullfile(R4,'B3.mat')); R = O.R; D = O.D;
n = numel(R)/size(D,1);
for i = 1:numel(R)
    s = ceil(i/n); d = D(s,:);
    [A,B,M,x] = synth({d(1),d(2),40,0.9,1,0.5,1,'g'},9e6+1000*i);
    R(i) = upd(R(i),N.R(i),A,B,M,x);
end
save(fullfile(out,'E3.mat'),'R','D');

%% E5
O = load(fullfile(R3,'E5.mat')); N = load(fullfile(R4,'B5.mat'));
R = O.R; snr = O.snr; Lv = O.Lv; ns = numel(snr); n5 = numel(R)/(ns*numel(Lv));
for i = 1:numel(R)
    iL = ceil(i/(n5*ns)); k = i-(iL-1)*n5*ns; r = k-(ceil(k/n5)-1)*n5;
    L = Lv(iL); seed = 1.1e7+1000*(r+100*iL); rng(seed,'twister'); p = 6;
    sen = [0.2 0.2; 0.8 0.2; 0.2 0.8; 0.8 0.8]; src = rand(p,2);
    d2 = (sen(:,1)-src(:,1)').^2 + (sen(:,2)-src(:,2)').^2;
    A = 1./(0.2^2+d2); A = A./vecnorm(A);
    M = masks(L,p,0.5); x = 1+2*rand(p,1); F = A*(M.*x')';
    E = randn(4,L); sg = norm(F,'fro')/norm(E,'fro')*10^(-snr(ceil(k/n5))/20);
    B = F + sg*E; P = mbls.prep(A,B); w = N.R(i); b = w.V(1);
    assert(w.iL == R(i).iL && w.s == R(i).s && abs(w.vt-R(i).vt) <= 1e-12*w.vt, ...
        'E5 instance %d was not reproduced',i);
    xh = mbls.solveX(P,b.M);
    R(i).cert = b.cert; R(i).mk = isequal(b.M,M); R(i).hm = mean(b.M(:)==M(:));
    R(i).ex = sqrt(mean((xh-x).^2)); R(i).time = w.th + b.time; R(i).v = b.vb;
end
save(fullfile(out,'E5.mat'),'R','snr','Lv');
fprintf('results_v4m written\n');
end

function o = upd(o,w,A,B,Mt,xt)
% Replace method 6 (BEB) of a v3 runall result by the v4 run w.
P = mbls.prep(A,B); b = w.V(1);
assert(abs(w.oracle-o.oracle) <= 1e-10*max(o.oracle,1e-12*P.c0) && ...
       abs(w.v5-o.v(5)) <= 1e-9*max(o.v(5),1e-12*P.c0),'instance was not reproduced');
x = mbls.solveX(P,b.M); F = A*(Mt.*xt(:)')';
o.v(6) = mbls.cost(P,b.M,x); o.tm(6) = o.tm(5) + b.time;
o.mk(6) = isequal(b.M,Mt); o.hm(6) = mean(b.M(:)==Mt(:));
o.ex(6) = sqrt(mean((x(:)-xt(:)).^2)); o.es(6) = mean((A*(b.M.*x(:)')' - F).^2,'all');
o.cert = b.cert; o.nodes = b.nodes; o.gap = (o.v(6)-min(b.lb,o.v(6)))/max(o.v(6),eps);
if o.cert, o.ref = o.v(6); else, o.ref = min([o.v o.oracle]); end
o.xmax = max(abs(x));
o.opt = double(o.v - o.ref <= max(1e-4*o.ref,1e-9*P.c0)); o.opt(isnan(o.v)) = nan;
end

function [A,M,x] = eight()
t = (-1:0.02:1)';
A = [sin(5*pi*t)./sqrt(t+2) exp(t).*t.^3 sin(3*pi*t) cos(7*t)./(2+t) t sin(2-t.^2)];
x = [1;-2;-1;-1;1;3];
M = [1 1 0 1 1 1; 1 0 1 0 1 1; 0 1 0 1 1 0; 1 1 1 0 0 0
     0 1 1 0 1 0; 1 1 1 1 0 0; 1 0 1 0 1 0; 0 1 0 0 0 1];
end

function [A,B,M,x] = synth(c,seed)
rng(seed,'twister'); [p,L,N,rho,a,q,xlo,ty] = c{:};
if ty == 'g'
    A = randn(N,p)*chol((1-rho)*eye(p)+rho*ones(p));
else
    A = linspace(-1,1,N)'.^(0:p-1);
end
M = masks(L,p,q);
x = (xlo+(3-xlo)*rand(p,1)).*sign(randn(p,1));
B = A*(M.*x')' + a*(2*rand(N,L)-1);
end

function M = masks(L,p,q)
while true
    M = double(rand(L,p) < q);
    if all(any(M,1)) && all(any(M,2)), return; end
end
end
