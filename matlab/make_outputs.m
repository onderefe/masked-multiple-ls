function make_outputs(src)
% MAKE_OUTPUTS  Figures (PDF + EPS) and LaTeX tables from the saved results.
%   make_outputs('results') or make_outputs('results_quick')
% Numbers in the tables come directly from the .mat files. summary.txt
% holds the numbers quoted in the text. No toolbox is needed.
here = fileparts(mfilename('fullpath')); root = fullfile(here,'..');
if nargin < 1, src = 'results'; end
R = fullfile(root,src); suf = extractAfter(src,'results');
fg = fullfile(root,['figs' suf]); tb = fullfile(root,['tables' suf]);
for d = {fg,tb}, if ~exist(d{1},'dir'), mkdir(d{1}); end, end
fs = fopen(fullfile(tb,'summary.txt'),'w'); nm = runall_names(); nM = numel(nm);
set(0,'defaultAxesFontName','Times','defaultAxesFontSize',8, ...
      'defaultTextFontName','Times','defaultLineLineWidth',1);
I = load(fullfile(R,'info.mat')); fprintf(fs,'%s\n',jsonencode(I.info));

%% E1 table: mask recovery per noise level, then detailed metrics at a=1
D = load(fullfile(R,'E1.mat')); Q = D.R; a = D.a; s = [Q.s]';
g = @(f) vertcat(Q.(f)); mk = g('mk'); hm = g('hm'); ex = g('ex'); es = g('es');
tm = g('tm'); op = g('opt');
f = fopen(fullfile(tb,'tab_e1.tex'),'w');
fprintf(f,'%s\n','\begin{tabular}{lcccccccc}\hline', ...
    ' & \multicolumn{4}{c}{Exact mask recovery} & \multicolumn{3}{c}{$a=1$} & Time \\', ...
    'Method & $a=0$ & $a=0.1$ & $a=0.5$ & $a=1$ & Bits [\%] & RMSE$_x$ & MSE$_f$ & [s] \\ \hline');
for j = 1:nM
    n = arrayfun(@(k) nnz(~isnan(mk(s==k,j))),1:numel(a));
    r = arrayfun(@(k) sum(mk(s==k,j),'omitnan'),1:numel(a));
    k = s==numel(a);
    fprintf(f,'%s & %d/%d & %d/%d & %d/%d & %d/%d & %.1f & %.3f & %s & %s \\\\\n', ...
        nm{j},reshape([r;n],1,[]),100*mean(hm(k,j),'omitnan'), ...
        median(ex(k,j),'omitnan'),num(median(es(k,j),'omitnan')), ...
        num(median(tm(:,j),'omitnan')));
end
fprintf(f,'%s\n','\hline\end{tabular}'); fclose(f);
fprintf(fs,'\nE1: BEB certified %d/%d; max BEB total time %.2f s\n', ...
    sum([Q.cert]),numel(Q),max(tm(:,6)));
mc = [Q.mcert]'; fprintf(fs,'E1: MILP certified %d/%d, median rel. gap %.3g\n', ...
    sum(mc,'omitnan'),nnz(~isnan(mc)),median([Q.mgap],'omitnan'));
fprintf(fs,'E1: optimal%% per method (all noise): %s\n',list(nm,op));
agree('E1',Q,fs);
fprintf(fs,'E1: MILP certified per noise level: %s\n', ...
    mat2str(arrayfun(@(k) sum(mc(s==k)==1),1:numel(a))));
starts('E1',Q,fs);
fprintf(fs,'E1: exact masks out of %d: %s\n',numel(Q),strjoin(arrayfun(@(j) ...
    sprintf('%s %d',nm{j},sum(mk(:,j),'omitnan')),1:nM,'UniformOutput',false),', '));

%% E1 figure: fits for the strongest noise level (first instance)
i = find(s==numel(a),1);
rng(7e6+1000*i,'twister'); t = (-1:0.02:1)';
A = [sin(5*pi*t)./sqrt(t+2) exp(t).*t.^3 sin(3*pi*t) cos(7*t)./(2+t) t sin(2-t.^2)];
x = [1;-2;-1;-1;1;3];
M = [1 1 0 1 1 1; 1 0 1 0 1 1; 0 1 0 1 1 0; 1 1 1 0 0 0
     0 1 1 0 1 0; 1 1 1 1 0 0; 1 0 1 0 1 0; 0 1 0 0 0 1];
F = A*(M.*x')'; B = F + a(end)*(2*rand(101,8)-1);
P = mbls.prep(A,B); [M1,x1,v1] = mbls.als(P,mbls.lsr(P));
[M1,x1,v1] = mbls.flip(P,M1,x1,v1);
assert(abs(v1-Q(i).v(5)) < 1e-9*v1,'E1 instance was not reproduced');
h = figure('Visible','off','Units','inches','Position',[0 0 7.1 2.9]);
tl = tiledlayout(h,2,4,'TileSpacing','compact','Padding','compact');
for l = 1:8
    ax = nexttile(tl); plot(ax,t,B(:,l),'.','Color',[.65 .65 .65],'MarkerSize',4);
    hold(ax,'on'); plot(ax,t,F(:,l),'k-','LineWidth',1.4);
    plot(ax,t,A*(M1(l,:)'.*x1),'r--'); grid(ax,'on'); xlim(ax,[-1 1]);
    title(ax,sprintf('$l=%d$',l),'Interpreter','latex');
end
lg = legend(ax,{'data','true','estimate'},'Orientation','horizontal','FontSize',7);
lg.Layout.Tile = 'north';
xlabel(tl,'$t$','Interpreter','latex'); out(h,fg,'fig_fits');
fprintf(fs,'E1 figure: instance %d, estimated mask exact = %d, x = %s\n', ...
    i,isequal(M1,M),mat2str(x1',5));

%% E1 figure: excess cost of every method
h = figure('Visible','off','Units','inches','Position',[0 0 3.5 2.5]);
ax = axes(h); hold(ax,'on'); ms = 'osd^'; v = g('v'); ref = [Q.ref]'; c0 = [Q.c0]';
for k = 1:numel(a)
    y = max((v(s==k,:)-ref(s==k))./c0(s==k),1e-12);
    plot(ax,(1:nM)+0.14*(k-2.5),median(y,1,'omitnan'),ms(k),'MarkerSize',4);
end
set(ax,'YScale','log','XTick',1:nM,'XTickLabel',nm,'XTickLabelRotation',45, ...
    'YLim',[5e-13 2],'XLim',[0.4 nM+0.6]); grid(ax,'on'); ax.YMinorGrid = 'off';
ylabel(ax,'median excess cost / data energy');
legend(ax,compose('a = %g',a),'Location','southeast','FontSize',6,'NumColumns',1);
out(h,fg,'fig_excess');

%% E2 tables
D = load(fullfile(R,'E2.mat')); Q = D.R; Sn = D.Sn; nS = size(Sn,1);
s = [Q.s]'; g = @(f) vertcat(Q.(f)); mk = g('mk'); tm = g('tm'); op = g('opt');
v = g('v'); ref = [Q.ref]'; meta = ~isnan(v(:,8));
f = fopen(fullfile(tb,'tab_e2.tex'),'w');
fprintf(f,'%s\n','\begin{tabular}{lccccccccccc}\hline', ...
    ' & \multicolumn{4}{c}{BEB (20 s limit)} & \multicolumn{5}{c}{Reference cost attained [\%]} & \multicolumn{2}{c}{True mask [\%]} \\', ...
    ['Scenario & Cert. & $n$ & Time [s] & Max gap [\%] & LSR & ALS-50 & LSR-ALS & LSR-ALS-F & BEB ' ...
     '& found by BEB & attains ref. \\ \hline']);
for k = 1:nS
    q = s==k; c = [Q(q).cert];
    orc = mean([Q(q).oracle]' <= ref(q).*(1+1e-4));
    fprintf(f,'%s & %.0f & %.0f & %s & %s & %.0f & %.0f & %.0f & %.0f & %.0f & %.0f & %.0f \\\\\n', ...
        Sn{k,1},sum(c),nnz(q),num(median(tm(q,6))),num(100*max([Q(q).gap])), ...
        100*mean(op(q,1)),100*mean(op(q,3)),100*mean(op(q,4)),100*mean(op(q,5)), ...
        100*mean(op(q,6)),100*mean(mk(q,6)),100*orc);
end
fprintf(f,'%s\n','\hline\end{tabular}'); fclose(f);
f = fopen(fullfile(tb,'tab_e2meta.tex'),'w'); J = [5 6 7 8 9 10 11];
fprintf(f,'%s\n','\begin{tabular}{lcccccccc}\hline', ...
    ['Scenario & LSR-ALS-F & BEB & MILP-OA & HGA & HGA-R & PSO & GA-MI ' ...
     '& MILP cert. \\ \hline']);
for k = 1:nS
    q = s==k & meta; ex2 = 100*(v(q,J)-ref(q))./ref(q);
    w = arrayfun(@num,max(median(ex2,1),0),'UniformOutput',false);
    fprintf(f,'%s & %s & %d/%d \\\\\n',Sn{k,1},strjoin(w,' & '), ...
        sum([Q(q).mcert]),nnz(q));
end
fprintf(f,'%s\n','\hline\end{tabular}'); fclose(f);
b = min(v(meta,8:11),[],2); e = v(meta,5); z = max(1e-4*e,1e-9*[Q(meta).c0]');
fprintf(fs,'\nE2: BEB certified %d/%d; best of 4 metaheuristics vs LSR-ALS-F (n=%d): better %d, equal %d, worse %d\n', ...
    sum([Q.cert]),numel(Q),nnz(meta),nnz(b<e-z),nnz(abs(b-e)<=z),nnz(b>e+z));
b = min(v(meta,8:11),[],2); e = v(meta,6);
fprintf(fs,'E2: best metaheuristic vs BEB: better %d, equal %d, worse %d\n', ...
    nnz(b<e-z),nnz(abs(b-e)<=z),nnz(b>e+z));
mc = [Q.mcert]'; fprintf(fs,'E2: MILP certified %d/%d; LSR-ALS-F optimal where BEB certified: %d/%d\n', ...
    sum(mc,'omitnan'),nnz(~isnan(mc)),sum(op([Q.cert]',5)),sum([Q.cert]));
fprintf(fs,'E2: median time per method: %s\n',list(nm,tm/100));
agree('E2',Q,fs); starts('E2',Q,fs);
fprintf(fs,'E2 (cert | certified but true mask costs more | BEB cost above true-mask cost | xmax>5 | best metaheuristic better/equal/worse than LSR-ALS-F)\n');
vo = [Q.oracle]'; ce = [Q.cert]'==1; c0 = [Q.c0]'; tol = max(1e-4*ref,1e-9*c0);
for k = 1:nS
    q = s==k; w = q & meta; bm = min(v(w,8:11),[],2)-v(w,5);
    fprintf(fs,'S%d | %d | %d | %d | %d | %d/%d/%d\n',k,nnz(q&ce), ...
        nnz(q & ce & vo-v(:,6) > tol),nnz(q & v(:,6)-vo > tol), ...
        nnz(q & [Q.xmax]'>5),nnz(bm < -tol(w)),nnz(abs(bm) <= tol(w)),nnz(bm > tol(w)));
end
w = ce & vo-v(:,6) > tol;
fprintf(fs,'E2: certified, true mask not optimal: %d of %d\n',nnz(w),nnz(ce));
fprintf(fs,'E2: metaheuristic times (min-max) HGA %.1f-%.1f, HGA-R %.1f-%.1f\n', ...
    min(tm(meta,8)),max(tm(meta,8)),min(tm(meta,9)),max(tm(meta,9)));

%% E3 figure and numbers
D = load(fullfile(R,'E3.mat')); Q = D.R; s = [Q.s]'; d = D.D;
tm = vertcat(Q.tm); c = [Q.cert]';
h = figure('Visible','off','Units','inches','Position',[0 0 3.5 2.0]);
tl = tiledlayout(h,1,2,'TileSpacing','compact','Padding','compact');
ti = {'$p=6$','$L=8$'}; xl = {'$L$','$p$'};
fprintf(fs,'\nE3 (p L | certified n | median t LSR-ALS-F, BEB | max gap %% | LSR-ALS-F = BEB)\n');
for k = 1:2
    ii = (1:5)+5*(k-1); X = d(ii,3-k); Y = nan(5,2);
    for j = 1:5
        q = s==ii(j); Y(j,:) = median(tm(q,[5 6]),1); vv = vertcat(Q(q).v);
        fprintf(fs,'%2d %2d | %2d %2d | %.4f %.2f | %.2f | %d\n',d(ii(j),:), ...
            sum(c(q)),nnz(q),Y(j,:),100*max([Q(q).gap]), ...
            nnz(abs(vv(:,5)-vv(:,6)) <= 1e-4*vv(:,6)));
    end
    ax = nexttile(tl); semilogy(ax,X,Y(:,1),'o-',X,Y(:,2),'s--','MarkerSize',4);
    grid(ax,'on'); ax.YMinorGrid = 'off'; xticks(ax,X); ylim(ax,[1e-4 100]);
    title(ax,ti{k},'Interpreter','latex'); xlabel(ax,xl{k},'Interpreter','latex');
    if k == 1
        ylabel(ax,'median time [s]');
        lg = legend(ax,{'LSR-ALS-F','BEB'},'FontSize',6,'Orientation','horizontal');
        lg.Layout.Tile = 'north';
    end
end
out(h,fg,'fig_scaling');

%% E4 figure: fraction of instances proved unique by the rank test
D = load(fullfile(R,'E4.mat')); Ns = D.Ns; Lm = D.Lm;
h = figure('Visible','off','Units','inches','Position',[0 0 7.1 2.0]);
tl = tiledlayout(h,1,numel(Ns),'TileSpacing','compact','Padding','compact');
fprintf(fs,'\nE4: n=%d per cell\n',D.n);
for k = 1:numel(Ns)
    Z = D.T{k}(:,:,1); N = Ns(k); ax = nexttile(tl);
    im = imagesc(ax,1:size(Z,2),2:Lm,Z,[0 1]); set(im,'AlphaData',~isnan(Z));
    set(ax,'YDir','normal'); hold(ax,'on'); colormap(ax,flipud(gray));
    xlim(ax,[1.5 N*Lm+1.5]);
    plot(ax,N*(2:Lm)-0.5,2:Lm,'r-','LineWidth',1.3);
    title(ax,sprintf('$N=%d$',N),'Interpreter','latex');
    xlabel(ax,'$p$','Interpreter','latex');
    if k == 1, ylabel(ax,'$L$','Interpreter','latex'); end
    for L = [4 6 8]
        fprintf(fs,'N=%d L=%d: unique fraction for p=2..%d: %s\n',N,L,N*L+1, ...
            mat2str(Z(L-1,2:N*L+1),2));
    end
    O = D.T{k}(:,:,3); fprintf(fs,'N=%d: largest open fraction %.2f\n',N,max(O(:)));
    last = arrayfun(@(L) max(Z(L-1,N*L:N*L+1)),2:Lm);
    fprintf(fs,'N=%d: largest unique fraction for p>=NL: %.2f\n',N,max(last));
end
cb = colorbar(ax); cb.Label.String = 'fraction unique';
out(h,fg,'fig_identifiability');

%% E5 figure
D = load(fullfile(R,'E5.mat')); Q = D.R; snr = D.snr; Lv = D.Lv;
h = figure('Visible','off','Units','inches','Position',[0 0 3.5 2.2]);
ax = axes(h); hold(ax,'on'); st = {'o-','s--'};
fprintf(fs,'\nE5 (L SNR | n, unique by rank test | certified | exact mask | Hamming %% | med x-RMSE | med time | BEB cost <= true-mask cost)\n');
for iL = 1:numel(Lv)
    y = nan(size(snr));
    for k = 1:numel(snr)
        q = Q([Q.iL]==iL & [Q.s]==k); y(k) = mean([q.mk]);
        fprintf(fs,'%2d %2d | %d %d | %d | %d | %.1f | %.3g | %.2f | %d\n', ...
            Lv(iL),snr(k),numel(q),nnz([q.id]==1),sum([q.cert]),sum([q.mk]), ...
            100*mean([q.hm]),median([q.ex]),median([q.time]), ...
            nnz([q.mk] | [q.v] <= [q.vt]*(1+1e-6)));
    end
    plot(ax,snr,100*y,st{iL},'MarkerSize',4);
    q = Q([Q.iL]==iL);
    fprintf(fs,'L=%d: ALS+flips start has the true mask, per SNR: %s; max time %.1f s\n', ...
        Lv(iL),mat2str(arrayfun(@(k) sum([q([q.s]==k).hmk]),1:numel(snr))),max([q.time]));
end
grid(ax,'on'); ylim(ax,[0 100]); xlabel(ax,'SNR [dB]');
ylabel(ax,'exact mask recovery [%]');
legend(ax,compose('L = %d',Lv),'Location','southeast','FontSize',7);
out(h,fg,'fig_sources');
w = [Q.mk]==1; e = abs([Q.v]-[Q.vt])./[Q.vt];
for ie = 1:3                            % no method or truth may beat a certificate
    Z = load(fullfile(R,sprintf('E%d.mat',ie))); Z = Z.R; v = vertcat(Z.v);
    b = min(min(v,[],2),[Z.oracle]'); c = [Z.cert]'==1;
    z = 2*max(1e-6*v(:,6),1e-10*[Z.c0]');
    fprintf(fs,'E%d: certified %d, certified BEB cost beaten by any method or the true mask: %d\n', ...
        ie,nnz(c),nnz(c & v(:,6)-b > z));
end
fprintf(fs,'E5: same mask, largest relative difference of the two computed costs: %.2g (80 dB), %.2g (other)\n', ...
    max(e(w & [Q.s]==numel(snr))),max(e(w & [Q.s]<numel(snr))));
fprintf(fs,'E5: same mask and relative difference > 1e-6: start correct %d, start wrong %d\n', ...
    nnz(w & e>1e-6 & [Q.hmk]==1),nnz(w & e>1e-6 & [Q.hmk]==0));
fclose(fs); type(fullfile(tb,'summary.txt'));
end

function agree(name,Q,fs)
% Two certified solvers must agree (only if the optimum is inside |x|<=5).
c = [Q.cert]' & [Q.mcert]'==1 & [Q.xmax]' <= 5; v = vertcat(Q.v);
d = abs(v(c,6)-v(c,7))./max(v(c,6),1e-6*[Q(c).c0]');
fprintf(fs,'%s: both certified %d, largest relative difference %.2g\n',name,nnz(c),max([d;0]));
w = [Q.cert]' & [Q.xmax]' <= 5; lb = [Q.mlb]'; ref = [Q.ref]'; c0 = [Q.c0]';
fprintf(fs,'%s: MILP lower bound above certified BEB optimum: %d\n', ...
    name,nnz(w & lb > ref*(1+1e-5)+1e-8*c0));
end

function starts(name,Q,fs)
% How often BEB and MILP-OA improved their common LSR-ALS-F start.
v = vertcat(Q.v); z = max(1e-4*v(:,5),1e-9*[Q.c0]');
fprintf(fs,'%s: start improved by BEB %d/%d, by MILP-OA %d/%d\n',name, ...
    nnz(v(:,6) < v(:,5)-z),numel(Q),nnz(v(:,7) < v(:,5)-z),nnz(~isnan(v(:,7))));
end

function t = list(nm,X)
t = strjoin(arrayfun(@(j) sprintf('%s %.3g',nm{j}, ...
    100*aux(X(:,j))),1:numel(nm),'UniformOutput',false),', ');
end
function y = aux(v)                     % mean for 0/1 data, median otherwise
v = v(~isnan(v)); if all(v==0|v==1), y = mean(v); else, y = median(v); end
end

function t = num(v)                     % compact LaTeX number
if v == 0, t = '0'; elseif v >= 100, t = sprintf('%.0f',v);
elseif v >= 10, t = sprintf('%.1f',v); elseif v >= 0.01, t = sprintf('%.2g',v);
else
    e = floor(log10(v)); t = sprintf('$%.1f\\!\\times\\!10^{%d}$',v/10^e,e);
end
end

function out(h,d,name)
exportgraphics(h,fullfile(d,[name '.pdf']),'ContentType','vector');
exportgraphics(h,fullfile(d,[name '.eps']),'ContentType','vector');
exportgraphics(h,fullfile(d,[name '.png']),'Resolution',150); close(h);
end
