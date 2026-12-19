%% Stage-2 tracker v2: strict 3-point initiation + M/N sustain + optional JPDA/IMM + boundary + reconnect
clear; clc; warning('off','all');
outdir = 'C:\zhaozifan\matlabdata';
if ~exist(outdir,'dir'); mkdir(outdir); end

scen = [10 60 150 300];
algos = {'cap5(ref)','cap25','cap-adaptive'};
ovr = { struct('mode','jpda','cap',5,'nM',2,'Qbank',[2 60],'coast',5,'reconnect',true,'boundary',true,'gate',12), ...
        struct('mode','jpda','cap',25,'nM',2,'Qbank',[2 60],'coast',5,'reconnect',true,'boundary',true,'gate',12), ...
        struct('mode','jpda','cap',5,'nM',2,'Qbank',[2 60],'coast',5,'reconnect',true,'boundary',true,'gate',12,'capAuto',true) };
rows = zeros(0,10);
cases = struct('plots',{},'truthPos',{},'meta',{},'nc',{});

for si = 1:numel(scen)
    cfgS = struct('dt',5,'T',40,'Rmax',30000,'seed',20261112, ...
                  'Pd',[0.92 0.90 0.55 0.85],'nc',scen(si), ...
                  'nClusters',0,'clusterSize',0);
    if scen(si) >= 100, cfgS.nClusters = 6; cfgS.clusterSize = 8; end
    [plots,truthPos,meta] = sim_scenario(cfgS);
    cases(si).plots = plots; cases(si).truthPos = truthPos;
    cases(si).meta = meta; cases(si).nc = scen(si);

    for ai = 1:numel(algos)
        cfg = struct('mode','gnn','nM',1,'Qbank',8,'gate',16,'cap',4, ...
                     'sustainM',2,'sustainN',5,'coast',4, ...
                     'initGate',300,'vmin',30,'vmax',700,'maxTracklets',300, ...
                     'reconnect',false,'boundary',false,'maxTracks',20, ...
                     'qualify',false,'qOut',0.42,'qKill',0.38,'wSnr',0.20,'reGate',600,'twoPoint',false,'autoTwo',false,'lamTP',3.5e-11,'fastRe',false,'dbgRe',false,'vPhysMax',350,'mqQ',0.45,'aGain',0,'clusterMode','off','clThr',500,'clMin',3,'capAuto',false,'capHi',25,'lamCap',1.5e-11);
        o = ovr{ai}; f = fieldnames(o);
        for k=1:numel(f), cfg.(f{k}) = o.(f{k}); end
        [outPts,outXYZ,info] = run_tracker(plots,cfgS,cfg,meta);
        m = b02_score(outPts,outXYZ,truthPos,cfgS);
        if false
            dmin=inf(size(outXYZ,1),1);
            for kk=1:size(outXYZ,1)
                tt=outPts(kk,1);
                dmin(kk)=min(vecnorm(squeeze(truthPos(:,:,tt))'-outXYZ(kk,:),2,2));
            end
            qTrue=info.outQ(dmin<600); qFalse=info.outQ(dmin>=600);
            fprintf('     [q] true n=%d: med %.3f p10 %.3f | false n=%d: med %.3f p90 %.3f\\n', ...
                numel(qTrue), median(qTrue), prctile(qTrue,10), numel(qFalse), median(qFalse), prctile(qFalse,90));
        end
        rows(end+1,:) = [scen(si), ai, m.hold, m.far, m.frag, m.time, m.cont, m.total, info.msMean, info.nIds]; %#ok<SAGROW>
        if false
            fprintf('     [reacq] pairs=%d fastOK=%d | gateFail=%d angFail=%d spdFail=%d | dvMin p10/p50/p90 = %.0f/%.0f/%.0f m (gate %.0f)\n', ...
                info.nRM, info.nFast, info.nRGate, info.nRAng, info.nRSpd, ...
                prctile(info.dvMin,10), median(info.dvMin), prctile(info.dvMin,90), cfg.reGate);
            fprintf('     [death] n=%d |v| med %.0f max %.0f m/s | range med %.1f km\\n', ...
                numel(info.vDeath), median(info.vDeath), max(info.vDeath), median(info.rDeath)/1000);
        end
        fprintf('nc=%3d %-16s | hold %5.1f far %5.1f frag %5.1f time %5.1f cont %5.1f | TOTAL %5.1f | %5.1f ms | ids %3d | false %4d\n', ...
                scen(si), algos{ai}, m.hold, m.far, m.frag, m.time, m.cont, m.total, ...
                info.msMean, info.nIds, m.nFalse);
    end
end
save(fullfile(outdir,'stage2_bench.mat'),'rows','scen','algos','cases','-v7.3');
Tn = table(rows(:,1),algos(rows(:,2))',rows(:,3),rows(:,4),rows(:,5),rows(:,6),rows(:,7),rows(:,8),rows(:,9),rows(:,10),'VariableNames',{'clutter','algo','hold','far','frag','time','cont','total','ms_per_scan','n_ids'});
writetable(Tn, fullfile(outdir,'stage2_bench.csv'));

f = figure('Visible','off','Position',[100 100 900 520]); hold on;
cols = lines(numel(algos));
hs = gobjects(1,numel(algos));
for ai = 1:numel(algos)
    m = rows(rows(:,2)==ai,:);
    hs(ai) = plot(m(:,1), m(:,8), '-o', 'Color', cols(ai,:), 'LineWidth', 2, 'MarkerFaceColor', cols(ai,:));
    plot(m(:,1), m(:,3), '--', 'Color', cols(ai,:), 'LineWidth', 1);
end
set(gca,'XScale','log'); grid on;
xlabel('clutter points per scan'); ylabel('score');
title('official score vs clutter (solid = total, dashed = hold rate)');
legend(hs, algos, 'Location','southwest','Interpreter','none');
exportgraphics(f, fullfile(outdir,'stage2_score_vs_clutter.png'), 'Resolution', 120);
fprintf('\nsaved -> %s\n', fullfile(outdir,'stage2_score_vs_clutter.png'));

%% ===================== scenario =====================
function [plots,truthPos,meta] = sim_scenario(cfg)
rng(cfg.seed,'twister');
dt=cfg.dt; T=cfg.T; Rmax=cfg.Rmax; Ntg=4;
F = eye(6); F(1,4)=dt; F(2,5)=dt; F(3,6)=dt;
X1=zeros(6,T); X1(:,1)=[9000;-7000;1500;-90;70;1];
X2=zeros(6,T); X2(:,1)=[12000;4000;2200;110;-45;0];
X3=zeros(6,T); X3(:,1)=[-9000;9000;900;70;-80;2];
X4=zeros(6,T); X4(:,1)=[7000;-9000;1300;30;120;0];
for t=2:T
    X1(:,t)=F*X1(:,t-1); X3(:,t)=F*X3(:,t-1); X4(:,t)=F*X4(:,t-1);
    X2(:,t)=F*X2(:,t-1);
    if t>20
        th=0.60*pi/180; Rz=[cos(th) -sin(th) 0; sin(th) cos(th) 0; 0 0 1];
        X2(4:6,t)=Rz*X2(4:6,t-1);
        X2(1:3,t)=X2(1:3,t-1)+dt*X2(4:6,t);
    end
end
XX={X1,X2,X3,X4};
truthPos=nan(3,Ntg,T);
for i=1:Ntg, truthPos(:,i,:)=XX{i}(1:3,:); end

sig_r=60; sig_az=0.30*pi/180; sig_el=0.50*pi/180;
plots=zeros(0,8);
for t=1:T
    rows=zeros(0,8);
    for i=1:Ntg
        if rand>cfg.Pd(i), continue; end
        p=truthPos(:,i,t); r=norm(p);
        az=atan2(p(2),p(1)); el=asin(max(-1,min(1,p(3)/r)));
        rr=r+sig_r*randn; aa=az+sig_az*randn; ee=el+sig_el*randn;
        if i==3, snr=0.18+0.05*randn; else, snr=0.62+0.10*randn; end
        rows(end+1,:)=[t, mod(aa,2*pi)/(2*pi), ee/(pi/2), rr/Rmax, ...
                       min(1,max(0,0.3+0.5*rand)), min(1,max(0,snr)), t, 0];
    end
    % nested clutter: always draw 300, keep the first cfg.nc -> levels are comparable
    ncAll=300;
    ca=2*pi*rand(ncAll,1); ce=(-2+32*rand(ncAll,1))*pi/180; cd=(0.05+0.95*rand(ncAll,1))*Rmax;
    nc=min(cfg.nc,ncAll);
    rows=[rows; [repmat(t,nc,1), ca(1:nc)/(2*pi), ce(1:nc)/(pi/2), cd(1:nc)/Rmax, ...
                 0.1+0.3*rand(nc,1), 0.05+0.15*rand(nc,1), repmat(t,nc,1), zeros(nc,1)]];
    for c=1:cfg.nClusters
        ra=2*pi*rand; re=(-2+32*rand)*pi/180; rd=(0.1+0.85*rand)*Rmax;
        ncl=cfg.clusterSize;
        a=ra+(0.6*pi/180)*randn(ncl,1); e=re+(0.6*pi/180)*randn(ncl,1);
        d=max(200,rd+250*randn(ncl,1));
        rows=[rows; [repmat(t,ncl,1), mod(a,2*pi)/(2*pi), e/(pi/2), d/Rmax, ...
                     0.1+0.3*rand(ncl,1), 0.05+0.2*rand(ncl,1), repmat(t,ncl,1), zeros(ncl,1)]];
    end
    rows(:,8)=(1:size(rows,1))';
    plots=[plots; rows]; %#ok<AGROW>
end
V = (Rmax^3/3)*2*pi*(cos(-2*pi/180)-cos(30*pi/180));
meta.lambda = (cfg.nc + cfg.nClusters*cfg.clusterSize)/V;
meta.V = V;
end

%% ===================== tracker =====================
function [outPts,outXYZ,info] = run_tracker(plots,cfgS,cfg,meta)
dt=cfgS.dt; T=cfgS.T; Rmax=cfgS.Rmax;
R=diag([60^2 70^2 90^2]); H=[eye(3) zeros(3)];
F=eye(6); F(1,4)=dt; F(2,5)=dt; F(3,6)=dt;
nM=cfg.nM;
if nM==1, Pi=1; else, Pi=[0.92 0.08;0.12 0.88]; end

tracks  = struct('id',{},'mu',{},'x',{},'P',{},'hh',{},'miss',{},'age',{}, ...
                 't0',{},'outc',{},'nisE',{},'tightE',{},'snrE',{},'qual',{},'buf',{});
morgue  = struct('id',{},'x',{},'t',{});
tracklet= struct('pred',{},'p1',{},'p3',{},'snr',{},'t',{});
nextID=1;
outPts=zeros(0,2); outXYZ=zeros(0,3); outQ=zeros(0,1);
ms=zeros(T,1); prevD=zeros(3,0); prevSnr=zeros(1,0); nFast=0; nMorgueSeen=0;
    nRM=0; nRGate=0; nRAng=0; nRSpd=0; dvMinAll=zeros(0,1); vDeath=zeros(0,1); rDeath=zeros(0,1);

for t=1:T
    t0=tic;
    Zt = plots(plots(:,1)==t,:);
    D  = plots_to_cart(Zt,Rmax);
    nD = size(D,2);
    snr = Zt(:,6)';
    if ~strcmp(cfg.clusterMode,'off') && nD>1
        [D, snr] = cluster_plots(D, snr, cfg.clThr, cfg.clMin, cfg.clusterMode);
        nD = size(D,2);
    end
    V   = meta.V;
    lam = max(1e-14, (nD - numel(tracks))/V);
    tp = cfg.twoPoint || (cfg.autoTwo && lam > cfg.lamTP);   % clutter-adaptive initiation
    capNow = cfg.cap;
    if cfg.capAuto && lam > cfg.lamCap, capNow = cfg.capHi; end

    % ---- amplitude/SNR likelihood for association (A-PDA style) ----
    % clutter dominates the low-SNR mode; weight detections against the running median
    if nD>0
        s0  = median(snr);
        tau = max(0.04, 0.5*std(snr));
        ws  = 1./(1+exp(-(snr - s0)/tau));
        mw  = max(1e-6, mean(ws));
        wsnr = (ws/mw).^cfg.aGain;      % normalised so only relative weights matter
    else
        wsnr = zeros(1,0);
    end

    for k=1:numel(tracks)
        [tracks(k).x,tracks(k).P,tracks(k).mu] = imm_predict(tracks(k).x,tracks(k).P,tracks(k).mu,F,cfg.Qbank,Pi,dt);
        tracks(k).age = tracks(k).age + 1;
    end

    nT = numel(tracks);
    XC=cell(1,nT); PC=cell(1,nT);
    for k=1:nT, [XC{k},PC{k}] = imm_combine(tracks(k).x,tracks(k).P,tracks(k).mu); end

    cand=cell(1,nT); d2a=cell(1,nT); qa=cell(1,nT);
    for k=1:nT
        S = H*PC{k}*H' + R; Si = S\eye(3); dS = det(S);
        if nD>0
            nu = D - H*XC{k};
            d2 = sum(nu.*(Si*nu),1);
        else
            d2 = zeros(1,0);
        end
        idx = find(d2 < cfg.gate);
        if numel(idx) > capNow
            [~,o] = sort(d2(idx)); idx = idx(o(1:capNow));
        end
        cand{k}=idx; d2a{k}=d2(idx);
        qa{k} = exp(-0.5*d2(idx))/((2*pi)^1.5*sqrt(dS)) .* wsnr(idx);
    end

    beta=cell(1,nT); beta0=ones(1,nT);
    if strcmp(cfg.mode,'jpda') && nT>0 && nD>0
        [beta,beta0] = jpda(cand,qa,nT,max(0.5,mean(cfgS.Pd)),lam);
    elseif nT>0 && nD>0
        M = gnn_match(cand,d2a,nT,cfg.gate);
        for m_=1:size(M,1)
            k=M(m_,1); jj=M(m_,2);
            pos = find(cand{k}==jj,1);
            if isempty(pos), continue; end
            beta{k}=zeros(1,numel(cand{k})); beta{k}(pos)=1;
            beta0(k)=0;
        end
    end

    if isfield(cfg,'dbg') && cfg.dbg && t<=14
        s = '';
        for k=1:nT
            s = [s sprintf(' [id%d n=%d b0=%.2g |b|=%.2g m=%d]', ...
                tracks(k).id, numel(cand{k}), beta0(k), sum(beta{k}), tracks(k).miss)]; %#ok<AGROW>
        end
        fprintf('  t=%2d nT=%d nD=%d lam=%.1e%s\n', t, nT, nD, lam, s);
    end

    for k=1:nT
        hit = ~isempty(beta{k}) && any(beta{k}>0) && (1-beta0(k)) > 0.5;
        if ~hit
            tracks(k).miss = tracks(k).miss + 1;
            tracks(k).hh = [tracks(k).hh(2:end), 0];
        else
            b = beta{k}(:);            % JPDA weights already sum to 1-beta0
            [tracks(k).x,tracks(k).P,tracks(k).mu] = imm_update( ...
                tracks(k).x,tracks(k).P,tracks(k).mu,D(:,cand{k}),H,R,b,beta0(k));
            tracks(k).miss = 0;
            tracks(k).hh = [tracks(k).hh(2:end), 1];
            % ---- quality evidence from the dominant detection ----
            [~,ip] = max(beta{k});
            dj = d2a{k}(ip);  sj = snr(cand{k}(ip));
            tracks(k).tightE = 0.8*tracks(k).tightE + 0.2*(dj < 4);
            tracks(k).nisE   = 0.8*tracks(k).nisE   + 0.2*min(dj,40);
            tracks(k).snrE   = 0.8*tracks(k).snrE   + 0.2*sj;
        end
    end

    % ---- keep a 3-deep position buffer (used for smoothed velocity on death) ----
    for k=1:numel(tracks)
        [xck,~] = imm_combine(tracks(k).x,tracks(k).P,tracks(k).mu);
        tracks(k).buf = [tracks(k).buf(:,2:3), xck(1:3)];
    end

    % ---- track quality score: hit rate + association tightness + SNR ----
    wS = cfg.wSnr; wSum = 0.80 + wS;
    for k=1:numel(tracks)
        nW = min(tracks(k).age, cfg.sustainN);
        hitRate = sum(tracks(k).hh) / max(1,nW);
        q = (0.30*hitRate ...
           + 0.25*tracks(k).tightE ...
           + 0.25*max(0, 1 - tracks(k).nisE/8) ...
           + wS*min(1, tracks(k).snrE/0.40)) / wSum;
        tracks(k).qual = q;
    end

    keep = true(1,numel(tracks));
    for k=1:numel(tracks)
        dead = false;
        if tracks(k).age >= cfg.sustainN && sum(tracks(k).hh) < cfg.sustainM, dead = true; end
        if tracks(k).miss >= cfg.coast, dead = true; end
        if cfg.qualify && tracks(k).age >= 6 && tracks(k).qual < cfg.qKill, dead = true; end
        if tp && tracks(k).age <= 2 && tracks(k).miss >= 1, dead = true; end
        if cfg.boundary
            [xck,~] = imm_combine(tracks(k).x,tracks(k).P,tracks(k).mu);
            if norm(xck(1:3)) > 1.02*Rmax
                tracks(k).outc = tracks(k).outc + 1;
                if tracks(k).outc >= 2, dead = true; end
            else
                tracks(k).outc = 0;
            end
        end
        if dead
            keep(k)=false;
            if cfg.reconnect
                [xck,~] = imm_combine(tracks(k).x,tracks(k).P,tracks(k).mu);
                vs = (tracks(k).buf(:,3)-tracks(k).buf(:,1))/(2*dt);
                if norm(vs) >= cfg.vmin && norm(vs) <= cfg.vPhysMax && tracks(k).qual >= cfg.mqQ
                    morgue(end+1) = struct('id',tracks(k).id, ...
                        'x',[tracks(k).buf(:,3); vs],'t',t); %#ok<SAGROW>
                end
                vDeath(end+1,1)=norm(xck(4:6)); rDeath(end+1,1)=norm(xck(1:3));
            end
        end
    end
    tracks = tracks(keep);
    if numel(morgue)>40, morgue = morgue(end-39:end); end

    % 3-point initiation (a) validate pending tracklets
    % any detection inside a track gate is not free for initiation
    used = false(1,nD);
    for k=1:numel(tracks)
        used(cand{k}) = true;
    end
    free = find(~used);

    stillKeep = true(1,numel(tracklet));
    for kk=1:numel(tracklet)
        if tracklet(kk).t ~= t-1, continue; end
        dd = vecnorm(D - tracklet(kk).pred, 2, 1);
        [dm, jm] = min(dd);
        if ~isempty(dm) && dm < cfg.initGate && ~used(jm)
            v = norm(tracklet(kk).p3 - tracklet(kk).p1)/(2*dt);
            if v >= cfg.vmin && v <= cfg.vmax
                x0 = [D(:,jm); (D(:,jm)-tracklet(kk).p1)/(2*dt)];
                P0 = diag([150^2 150^2 150^2 120^2 120^2 120^2]);
                nm = cfg.nM;
                tracks(end+1) = struct('id',nextID,'mu',ones(nm,1)/nm,'x',repmat(x0,1,nm), ...
                    'P',repmat(P0,[1 1 nm]),'hh',[0 0 0 0 1],'miss',0,'age',1, ...
                    't0',t,'outc',0,'nisE',6,'tightE',0.35,'snrE',0.25,'qual',0.5, ...
                    'buf',repmat(x0(1:3),1,3)); %#ok<SAGROW>
                nextID=nextID+1;
                used(jm) = true;
                if cfg.reconnect
                    [tid,morgue] = try_reconnect(tracks(end).id, ...
                        tracks(end).x,tracks(end).mu,morgue,t,dt);
                    tracks(end).id = tid;
                end
                stillKeep(kk)=false;
            end
        end
    end
    tracklet = tracklet(stillKeep);

    % (b) build new pairs from consecutive scans
    free = find(~used);
    if ~isempty(free) && ~isempty(prevD)
        P2=zeros(0,2); S2=zeros(0,1);
        for jj=free
            d = vecnorm(prevD - D(:,jj),2,1);
            sp = d/dt;
            ii = find(sp>=cfg.vmin & sp<=cfg.vmax);
            for q=ii
                P2(end+1,:)=[jj q]; %#ok<SAGROW>
                S2(end+1,1)=snr(jj)+prevSnr(q); %#ok<SAGROW>
            end
        end
        if ~isempty(P2)
            [Ssort,o]=sort(S2,'descend');
            P2=P2(o,:);
            if size(P2,1)>cfg.maxTracklets, P2=P2(1:cfg.maxTracklets,:); Ssort=Ssort(1:cfg.maxTracklets); end
            for r=1:size(P2,1)
                jj=P2(r,1); ii=P2(r,2);
                p1=prevD(:,ii); p3=D(:,jj);
                % ---- prediction-guided fast re-acquisition (2 points, morgue driven) ----
                if (cfg.fastRe || cfg.dbgRe) && ~isempty(morgue)
                    vnew = (p3-p1)/dt;
                    hitM = 0; bdM = inf; dvMin = inf;
                    nRM = nRM + 1;
                    for mI = 1:numel(morgue)
                        dtg = (t-morgue(mI).t)*dt;
                        if dtg<=0 || dtg>60, continue; end
                        xp = morgue(mI).x(1:3) + morgue(mI).x(4:6)*dtg;
                        dv = norm(p3-xp);
                        if dv<dvMin, dvMin=dv; end
                        if dv>cfg.reGate, nRGate=nRGate+1; continue; end
                        vold = morgue(mI).x(4:6);
                        if norm(vold)>1
                            ang = acosd(max(-1,min(1,(vnew'*vold)/(norm(vnew)*norm(vold)))));
                            if ang>35, nRAng=nRAng+1; continue; end
                            if abs(norm(vnew)-norm(vold))/max(1,norm(vold))>0.5, nRSpd=nRSpd+1; continue; end
                        end
                        if dv<bdM, bdM=dv; hitM=mI; end
                    end
                    if isfinite(dvMin), dvMinAll(end+1,1)=dvMin; end
                    if hitM>0 && cfg.fastRe
                        x0=[p3; vnew];
                        P0=diag([120^2 120^2 120^2 100^2 100^2 100^2]);
                        nm=cfg.nM;
                        tracks(end+1) = struct('id',morgue(hitM).id,'mu',ones(nm,1)/nm, ...
                            'x',repmat(x0,1,nm),'P',repmat(P0,[1 1 nm]),'hh',[0 0 0 0 1], ...
                            'miss',0,'age',1,'t0',t,'outc',0,'nisE',4,'tightE',0.6, ...
                            'snrE',0.4,'qual',0.65); %#ok<SAGROW>
                        morgue(hitM)=[]; nFast=nFast+1;
                        used(jj)=true;
                        continue;
                    end
                end
                if cfg.twoPoint
                    x0=[p3; (p3-p1)/dt];
                    P0=diag([160^2 160^2 160^2 150^2 150^2 150^2]);
                    nm=cfg.nM;
                    tracks(end+1) = struct('id',nextID,'mu',ones(nm,1)/nm, ...
                        'x',repmat(x0,1,nm),'P',repmat(P0,[1 1 nm]),'hh',[0 0 0 1 1], ...
                        'miss',0,'age',2,'t0',t,'outc',0,'nisE',5,'tightE',0.5, ...
                        'snrE',0.3,'qual',0.55); %#ok<SAGROW>
                    nextID=nextID+1; used(jj)=true;
                else
                    tracklet(end+1) = struct('pred',2*p3-p1,'p1',p1,'p3',p3, ...
                        'snr',Ssort(r),'t',t); %#ok<SAGROW>
                end
            end
        end
    end
    if numel(tracklet)>cfg.maxTracklets
        tracklet = tracklet(end-cfg.maxTracklets+1:end);
    end
    prevD = D(:,free); prevSnr = snr(free);

    if numel(tracks) > cfg.maxTracks
        [~,o] = sort(arrayfun(@(s) s.qual, tracks), 'descend');
        tracks = tracks(o(1:cfg.maxTracks));
    end

    for k=1:numel(tracks)
        [xck,~] = imm_combine(tracks(k).x,tracks(k).P,tracks(k).mu);
        if cfg.boundary && norm(xck(1:3))>1.02*Rmax, continue; end
        if cfg.qualify && tracks(k).age >= 3 && tracks(k).qual < cfg.qOut, continue; end
        outXYZ(end+1,:) = xck(1:3)';            %#ok<SAGROW>
        outPts(end+1,:) = [t, tracks(k).id];    %#ok<SAGROW>
        outQ(end+1,1)  = tracks(k).qual;        %#ok<SAGROW>
    end
    ms(t)=1000*toc(t0);
end

info.msMean=mean(ms); info.msMax=max(ms); info.nIds=numel(unique(outPts(:,2)));
info.outQ=outQ; info.nFast=nFast; info.nMorgue=numel(morgue);
info.vDeath=vDeath; info.rDeath=rDeath;
info.nRM=nRM; info.nRGate=nRGate; info.nRAng=nRAng; info.nRSpd=nRSpd; info.dvMin=dvMinAll;
end

%% ===================== helpers =====================
function D = plots_to_cart(Z,Rmax)
D=zeros(3,size(Z,1));
for j=1:size(Z,1)
    r=Z(j,4)*Rmax; az=Z(j,2)*2*pi; el=Z(j,3)*pi/2;
    D(:,j)=[r*cos(el)*cos(az); r*cos(el)*sin(az); r*sin(el)];
end
end

function Q = qmat(q,dt)
Q = q*kron(eye(3),[dt^4/4 dt^3/2; dt^3/2 dt^2]);
end

function [x,P,mu] = imm_predict(x,P,mu,F,Qbank,Pi,dt)
nM=size(x,2);
if nM==1
    x=F*x; P=F*P*F'+qmat(Qbank,dt); mu=1; return;
end
cbar=Pi'*mu(:);
muij=(Pi.*repmat(mu(:),1,nM))./repmat(max(cbar,1e-12)',nM,1);
x0=zeros(size(x)); P0=zeros(size(P));
for j=1:nM
    for i=1:nM, x0(:,j)=x0(:,j)+muij(i,j)*x(:,i); end
    for i=1:nM
        d=x(:,i)-x0(:,j);
        P0(:,:,j)=P0(:,:,j)+muij(i,j)*(P(:,:,i)+d*d');
    end
    x0(:,j)=F*x0(:,j);
    P0(:,:,j)=F*P0(:,:,j)*F'+qmat(Qbank(j),dt);
end
x=x0; P=P0; mu=cbar;
end

function [xc,Pc] = imm_combine(x,P,mu)
xc=x*mu(:); Pc=zeros(size(P,1));
for i=1:size(x,2)
    d=x(:,i)-xc;
    Pc=Pc+mu(i)*(P(:,:,i)+d*d');
end
end

function [x,P,mu] = imm_update(x,P,mu,z,H,R,b,b0)
nM=size(x,2); L=zeros(nM,1);
for i=1:nM
    S=H*P(:,:,i)*H'+R; K=P(:,:,i)*H'/S;
    nu=z-H*x(:,i);
    nubar=nu*b(:);
    spread=zeros(3);
    for j=1:numel(b), spread=spread+b(j)*(nu(:,j)*nu(:,j)'); end
    x(:,i)=x(:,i)+K*nubar;
    P(:,:,i)=b0*P(:,:,i)+(1-b0)*(P(:,:,i)-K*S*K')+K*(spread-nubar*nubar')*K';
    L(i)=exp(-0.5*(nubar'*(S\nubar)))/sqrt(det(S)+1e-30);
end
if nM>1
    mu=mu(:).*L; s=sum(mu);
    if s<=0, mu=ones(nM,1)/nM; else, mu=mu/s; end
end
end

function [beta,beta0] = jpda(cand,qall,nT,Pd,lam)
beta=cell(1,nT); beta0=ones(1,nT);
nCand=cellfun(@numel,cand);
if nT==0 || all(nCand==0), return; end
% per-track PDA fallback only when the joint problem is genuinely too large
if nT>6 || prod(1+nCand) > 20000
    for k=1:nT
        if isempty(cand{k}), continue; end
        q=qall{k}; a=(lam/Pd)*max(1e-9,(1-Pd));
        beta{k}=q./(a+sum(q)); beta0(k)=a/(a+sum(q));
    end
    return;
end
logq=cell(1,nT);
for k=1:nT, logq{k}=log(max(qall{k},1e-300)); end
nDmax=max([0,cand{:}]);
if nDmax==0, return; end

acc=-inf(nT,nDmax); acc0=-inf(1,nT);
Zsum=-inf; best=-inf; nEv=0;
lp0=log(max(1e-12,1-Pd)); lp1=log(max(1e-12,Pd)); llam=log(lam);

% explicit DFS stack: no shared mutable state across recursion levels
cap=3000;
sk=zeros(cap,1); sl=zeros(cap,1);
su=zeros(cap,nDmax+1,'uint8'); sa=zeros(cap,nT);
top=1; sk(1)=1; sl(1)=0; sa(1,:)=0;

while top>=1
    ck=sk(top); lw=sl(top); us=su(top,:); as=sa(top,:);
    top=top-1;
    if nEv>=4000, break; end
    if ck>nT
        nEv=nEv+1; Zsum=lse(Zsum,lw);
        if lw>best, best=lw; end
        for k2=1:nT
            j=as(k2);
            if j>0, acc(k2,j)=lse(acc(k2,j),lw); else, acc0(k2)=lse(acc0(k2),lw); end
        end
        continue;
    end
    k=ck;
    nwl=lw+lp0;                                   % this track gets no detection
    if nwl>=best-45 && top<cap-10
        top=top+1; sk(top)=ck+1; sl(top)=nwl; su(top,:)=us; sa(top,:)=as; sa(top,k)=0;
    end
    for jj=1:numel(cand{k})                       % or one of its gated detections
        j=cand{k}(jj);
        if us(j), continue; end
        nwl=lw+lp1+logq{k}(jj)-llam;
        if nwl<best-45 || top>=cap-10, continue; end
        top=top+1; sk(top)=ck+1; sl(top)=nwl;
        su(top,:)=us; su(top,j)=true; sa(top,:)=as; sa(top,k)=j;
    end
end

if ~isfinite(Zsum), return; end
for k=1:nT
    beta{k}=zeros(1,numel(cand{k}));
    for jj=1:numel(cand{k})
        v=acc(k,cand{k}(jj));
        if isfinite(v), beta{k}(jj)=exp(v-Zsum); end
    end
    beta0(k)=exp(min(0,acc0(k)-Zsum));
end
end
function y=lse(a,b)
if a==-inf, y=b; return; end
if b==-inf, y=a; return; end
m=max(a,b); y=m+log1p(exp(min(a,b)-m));
end

function M = gnn_match(cand,d2all,nT,gate)
nD=max([0,cand{:}]);
if nT==0 || nD==0, M=zeros(0,2); return; end
C=1e6*ones(nT,nD);
for k=1:nT, C(k,cand{k})=d2all{k}; end
M=matchpairs(C,gate);
end

function [id,morgue] = try_reconnect(id,x,mu,morgue,t,dt)
xc=x*mu(:); best=-1; bd=inf;
for m=1:numel(morgue)
    dtg=(t-morgue(m).t)*dt;
    if dtg<=0 || dtg>60, continue; end
    xp=morgue(m).x(1:3)+morgue(m).x(4:6)*dtg;
    d=norm(xc(1:3)-xp);
    if d<1500 && d<bd
        v1=xc(4:6); v2=morgue(m).x(4:6);
        if norm(v1)>1 && norm(v2)>1
            ang=acosd(max(-1,min(1,(v1'*v2)/(norm(v1)*norm(v2)))));
            if ang>50, continue; end
        end
        bd=d; best=m;
    end
end
if best>0, id=morgue(best).id; morgue(best)=[]; end
end

function [D2, s2] = cluster_plots(D, s, thr, minSize, mode)
% single-linkage clustering of plots within one scan; either merge to centroid or discard
n = size(D,2);
lab = zeros(1,n); c = 0;
for i=1:n
    if lab(i) ~= 0, continue; end
    c = c+1; lab(i)=c; queue=i;
    while ~isempty(queue)
        j = queue(1); queue(1) = [];
        d = vecnorm(D - D(:,j), 2, 1);
        nb = find(d < thr & lab==0);
        lab(nb) = c; queue = [queue nb]; %#ok<AGROW>
    end
end
keepD = zeros(3,0); keepS = zeros(1,0);
for k=1:c
    idx = find(lab==k);
    if numel(idx) >= minSize
        switch mode
            case 'discard'
                continue;
            case 'centroid'
                keepD(:,end+1) = mean(D(:,idx),2);
                keepS(end+1) = max(s(idx));
        end
    else
        keepD = [keepD D(:,idx)]; %#ok<AGROW>
        keepS = [keepS s(idx)];   %#ok<AGROW>
    end
end
D2 = keepD; s2 = keepS;
end
%% ===================== scoring =====================
function m = b02_score(outPts,outXYZ,truthPos,cfgS)
T=cfgS.T; Ntg=size(truthPos,2); MATCH_R=600;
matchedID=zeros(Ntg,T);
for t=1:T
    idxO=find(outPts(:,1)==t);
    if isempty(idxO), continue; end
    for i=1:Ntg
        d=vecnorm(outXYZ(idxO,:)-truthPos(:,i,t)',2,2);
        [dm,im]=min(d);
        if dm<MATCH_R, matchedID(i,t)=outPts(idxO(im),2); end
    end
end
hold_i=zeros(1,Ntg); frag_i=zeros(1,Ntg); time_i=zeros(1,Ntg); cont_i=zeros(1,Ntg);
TT=3*cfgS.dt;
for i=1:Ntg
    mv=matchedID(i,:); hit=mv>0;
    hold_i(i)=sum(hit)/T;
    idsI=unique(mv(mv>0));
    frag_i(i)=1/max(1,numel(idsI));
    if isempty(idsI)
        MT=TT+50;
    else
        st=inf;
        for k=1:numel(idsI), st=min(st,min(outPts(outPts(:,2)==idsI(k),1))); end
        MT=st*cfgS.dt;
    end
    time_i(i)=1-max(min(MT-TT,50),0)/50;
    mp=0;
    for k=1:numel(idsI), mp=max(mp,sum(mv==idsI(k))); end
    cont_i(i)=min(1,mp/(T-2));
end
nOut=size(outPts,1); d2t=inf(nOut,1);
for k=1:nOut
    t=outPts(k,1);
    d2t(k)=min(vecnorm(squeeze(truthPos(:,:,t))'-outXYZ(k,:),2,2));
end
m.hold=100*mean(hold_i); m.frag=100*mean(frag_i);
m.time=100*mean(time_i); m.cont=100*mean(cont_i);
m.nFalse=sum(d2t>=MATCH_R); m.nOut=nOut;
m.far=100*max(0,1-m.nFalse/(Ntg*T));
m.total=0.3*m.hold+0.1*m.far+0.2*m.frag+0.2*m.time+0.2*m.cont;
end
