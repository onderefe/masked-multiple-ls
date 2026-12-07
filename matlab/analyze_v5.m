function analyze_v5(rdir)
% ANALYZE_V5  Part 2 of the v5 revision: E2 with equal budgets on all 200
% instances. Combines ../results_v4m/E2.mat (LSR, ALS-1, ALS-50, LSR-ALS,
% LSR-ALS-F, BEB of the v4 run) with ../<rdir>/E2fair.mat (seven methods,
% budget T each). Writes ../tables_v5/{tab_e2_v5,tab_e2meta_v5}.tex and
% summary_v5.txt. Statistics: Wilson 95% intervals, median and IQR, exact
% McNemar tests with Holm correction. No toolbox is needed.
if nargin < 1, rdir = 'results_v5'; end
here = fileparts(mfilename('fullpath')); addpath(here);
tb = fullfile(here,'..','tables_v5'); if ~exist(tb,'dir'), mkdir(tb); end
D = load(fullfile(here,'..','results_v4m','E2.mat')); Q = D.R(:); Sn = D.Sn;
F = load(fullfile(here,'..',rdir,'E2fair.mat')); W = F.R(:); T = F.T;
ii = [W.i]'; Q = Q(ii); n = numel(Q); s = [Q.s]'; nS = size(Sn,1);
assert(all(s == [W.s]'),'scenario mismatch');
c0 = [Q.c0]'; v5 = arrayfun(@(q) q.v(5),Q);
assert(all(abs(v5-[W.v5]') <= 1e-10*c0),'E2 instances were not reproduced');
% methods: 1 LSR 2 ALS-1 3 ALS-50 4 LSR-ALS 5 LSR-ALS-F 6 BEB | 7.. new
nm = {'LSR','ALS-1','ALS-50','LSR-ALS','LSR-ALS-F','BEB','HGA','HGA-R','HGA-R-W', ...
      'PSO','GA-MI','GA-MI-W','MILP-OA'};
V = [vertcat(Q.v) vertcat(W.v)]; V = V(:,[1:6 12:18]);
TM = [vertcat(Q.tm) vertcat(W.tm)]; TM = TM(:,[1:6 12:18]);
MK = [vertcat(Q.mk) vertcat(W.mk)]; MK = MK(:,[1:6 12:18]);
TM(:,13) = TM(:,13) + TM(:,5);            % MILP-OA time includes its start
ce = [Q.cert]'==1; vo = [Q.oracle]';
% Reference: certified BEB cost; otherwise the lowest cost of all 13
% methods and of the refitted true mask.
ref = min([V vo],[],2); ref(ce) = V(ce,6);
tol = max(1e-4*ref,1e-9*c0); AT = V - ref <= tol;
EX = 100*max(V - ref,0)./ref;            % excess cost [%]
fs = fopen(fullfile(tb,'summary_v5.txt'),'w'); c1 = onCleanup(@() fclose(fs));
fprintf(fs,'E2, equal budget T = %g s, n = %d instances\n',T,n);
fprintf(fs,'certified BEB beaten beyond tol by any method or true mask: %d\n', ...
    nnz(ce & min([V(:,[1:5 7:13]) vo],[],2) < ref - max(1e-6*ref,1e-10*c0)));
fprintf(fs,'\nmethod | attained (95%% Wilson CI) | exact mask (95%% CI) | median excess %% [IQR] | median time, max time [s]\n');
for m = 1:13
    [l,u] = wilson(sum(AT(:,m)),n); [l2,u2] = wilson(sum(MK(:,m)),n);
    fprintf(fs,'%-9s | %3d/%d %.0f%% (%.0f-%.0f) | %3d %.0f%% (%.0f-%.0f) | %s [%s, %s] | %.3g, %.3g\n', ...
        nm{m},sum(AT(:,m)),n,100*mean(AT(:,m)),100*l,100*u,sum(MK(:,m)), ...
        100*mean(MK(:,m)),100*l2,100*u2,num(median(EX(:,m))), ...
        num(prc(EX(:,m),25)),num(prc(EX(:,m),75)),median(TM(:,m)),max(TM(:,m)));
end
% McNemar tests on "attains the reference"
pr = [7 5; 8 5; 9 5; 10 5; 11 5; 12 5; 13 5; 6 5; 9 8; 12 11; 9 6; 12 6];
pv = zeros(size(pr,1),1); bc = zeros(size(pr,1),2);
for k = 1:size(pr,1)
    a = AT(:,pr(k,1)); b = AT(:,pr(k,2));
    bc(k,:) = [nnz(a&~b) nnz(~a&b)]; pv(k) = mcnemar(bc(k,1),bc(k,2));
end
ph = holm(pv);
fprintf(fs,'\nExact McNemar (attains reference), Holm-adjusted over %d tests\n',numel(pv));
fprintf(fs,'A vs B | A only | B only | p | p Holm\n');
for k = 1:size(pr,1)
    fprintf(fs,'%s vs %s | %d | %d | %.2g | %.2g\n',nm{pr(k,1)},nm{pr(k,2)}, ...
        bc(k,1),bc(k,2),pv(k),ph(k));
end
z = max(1e-4*V(:,5),1e-9*c0);
fprintf(fs,'\nimproves the LSR-ALS-F start (beyond 1e-4 rel.):');
for m = [6:13], fprintf(fs,' %s %d,',nm{m},nnz(V(:,m) < V(:,5)-z)); end
fprintf(fs,'\nworse than LSR-ALS-F:');
for m = [7:13], fprintf(fs,' %s %d,',nm{m},nnz(V(:,m) > V(:,5)+z)); end
b = min(V(:,[7 8 10 11]),[],2);
fprintf(fs,'\nbest random-start metaheuristic vs LSR-ALS-F: better %d, equal %d, worse %d\n', ...
    nnz(b < V(:,5)-z),nnz(abs(b-V(:,5)) <= z),nnz(b > V(:,5)+z));
b = min(V(:,7:12),[],2); z6 = max(1e-4*V(:,6),1e-9*c0);
fprintf(fs,'best of six metaheuristics vs BEB: better %d, equal %d, worse %d\n', ...
    nnz(b < V(:,6)-z6),nnz(abs(b-V(:,6)) <= z6),nnz(b > V(:,6)+z6));
fprintf(fs,'MILP-OA certified %d/%d\n',sum([W.mcert]),n);
fprintf(fs,'reference from certified BEB: %d\n',nnz(ce));
[~,who] = min([V vo],[],2);
fprintf(fs,'uncertified: lowest cost from %s\n',strjoin(arrayfun(@(m) sprintf('%s %d', ...
    lab(m,nm),nnz(~ce & who==m)),unique(who(~ce))','UniformOutput',false),', '));

%% Table II: BEB and the fast methods, with the new reference
f = fopen(fullfile(tb,'tab_e2_v5.tex'),'w');
fprintf(f,'%s\n','\begin{tabular}{lccccccccccc}\hline', ...
    ' & \multicolumn{4}{c}{BEB (20 s limit)} & \multicolumn{5}{c}{Reference cost attained [\%]} & \multicolumn{2}{c}{True mask [\%]} \\', ...
    ['Scenario & Cert. & $n$ & Time [s] & Max gap [\%] & LSR & ALS-50 & LSR-ALS & LSR-ALS-F & BEB ' ...
     '& found by BEB & attains ref. \\ \hline']);
gap = [Q.gap]'; orc = vo - ref <= tol;
for k = 1:nS
    q = s==k;
    fprintf(f,'%s & %d & %d & %s & %s & %.0f & %.0f & %.0f & %.0f & %.0f & %.0f & %.0f \\\\\n', ...
        Sn{k,1},nnz(q&ce),nnz(q),num(median(TM(q,6))),num(100*max(gap(q))), ...
        100*mean(AT(q,1)),100*mean(AT(q,3)),100*mean(AT(q,4)),100*mean(AT(q,5)), ...
        100*mean(AT(q,6)),100*mean(MK(q,6)),100*mean(orc(q)));
end
fprintf(f,'\\hline All & %d & %d & %s & %s & %s & %s & %s & %s & %s & %s & %s \\\\\n', ...
    nnz(ce),n,num(median(TM(:,6))),num(100*max(gap)),ci(AT(:,1)),ci(AT(:,3)), ...
    ci(AT(:,4)),ci(AT(:,5)),ci(AT(:,6)),ci(MK(:,6)),ci(orc));
fprintf(f,'%s\n','\hline\end{tabular}'); fclose(f);

%% Table III: equal-budget comparison
J = [5 6 7 8 9 10 11 12 13];
f = fopen(fullfile(tb,'tab_e2meta_v5.tex'),'w');
fprintf(f,'%s\n','\begin{tabular}{lccccccccc}\hline', ...
    ['Scenario & LSR-ALS-F & BEB & HGA & HGA-R & HGA-R-W & PSO & GA-MI & GA-MI-W & MILP-OA \\ ' ...
     '\hline']);
for k = 1:nS
    q = s==k;
    w = arrayfun(@(m) mi(EX(q,m)),J,'UniformOutput',false);
    fprintf(f,'%s & %s \\\\\n',Sn{k,1},strjoin(w,' & '));
end
fprintf(f,'\\hline Attained [\\%%] & %s \\\\\n',strjoin(arrayfun(@(m) ci(AT(:,m)),J,'UniformOutput',false),' & '));
fprintf(f,'Exact mask [\\%%] & %s \\\\\n',strjoin(arrayfun(@(m) ci(MK(:,m)),J,'UniformOutput',false),' & '));
fprintf(f,'Median time [s] & %s \\\\\n',strjoin(arrayfun(@(m) num(median(TM(:,m))),J,'UniformOutput',false),' & '));
fprintf(f,'%s\n','\hline\end{tabular}'); fclose(f);
fprintf('analyze_v5: tables written to %s\n',tb);
end

function s = lab(m,nm), if m <= numel(nm), s = nm{m}; else, s = 'true mask'; end, end
function y = prc(x,p)                    % percentile, linear interpolation
x = sort(x(~isnan(x))); k = numel(x); if k == 0, y = nan; return; end
r = 1 + (k-1)*p/100; lo = floor(r); y = x(lo) + (r-lo)*(x(min(lo+1,k))-x(lo));
end
function s = mi(x)                        % median [IQR] cell entry
s = sprintf('%s [%s]',num(median(x)),num(prc(x,75)-prc(x,25)));
end
function s = ci(a)                        % percentage with Wilson 95% interval
[l,u] = wilson(sum(a),numel(a));
s = sprintf('%.0f (%.0f--%.0f)',100*mean(a),100*l,100*u);
end
function [l,u] = wilson(k,n)
z = 1.959963984540054; p = k/n; d = 1 + z^2/n;
c = (p + z^2/(2*n))/d; h = z*sqrt(p*(1-p)/n + z^2/(4*n^2))/d;
l = max(c-h,0); u = min(c+h,1);
end
function p = mcnemar(b,c)                 % exact two-sided McNemar test
m = b + c; if m == 0, p = 1; return; end
k = min(b,c); p = min(1, 2*sum(exp(gammaln(m+1)-gammaln((0:k)+1)-gammaln(m-(0:k)+1) - m*log(2))));
end
function q = holm(p)
[ps,o] = sort(p); m = numel(p); a = min(1,(m-(0:m-1)').*ps); a = cummax(a); q = zeros(size(p)); q(o) = a;
end
function s = num(x)
if isnan(x), s = '--'; elseif x == 0, s = '0'; elseif abs(x) >= 100, s = sprintf('%.0f',x);
elseif abs(x) >= 1, s = sprintf('%.1f',x); elseif abs(x) >= 0.01, s = sprintf('%.2g',x);
else, e = floor(log10(abs(x))); s = sprintf('$%.1f\\!\\times\\!10^{%d}$',x/10^e,e); end
end
