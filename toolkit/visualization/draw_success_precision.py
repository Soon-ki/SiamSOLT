import matplotlib.pyplot as plt
import numpy as np

from .draw_utils import COLOR, LINE_STYLE
import matplotlib as mpl

mpl.rcParams['text.usetex'] = False  # not really needed


def draw_success_precision(success_ret, name, videos, attr, precision_ret=None, norm_precision_ret=None, bold_name=None, axis=[0, 1]):
    """
    name                模型名
    videos              dataset.videos即 jsom文件中的videos
    attr                ALL代表全部model
    success_ret         代表success数据
    precision_ret       代表precision数据
    norm_precision_ret  代表norm后的precision数据
    bold_name           代表要加粗的模型标签

    """
    # success plot
    fig, ax = plt.subplots(figsize=(10, 10))
    ax.grid(b=True)
    ax.set_aspect(1)
    plt.xlabel('Overlap threshold', fontsize=25)
    plt.ylabel('Success rate', fontsize=25)

    if attr == 'ALL':
        plt.title(r'\textbf{Success plots of OPE on %s}' % (name))
    else:
        #plt.title(r'\textbf{Success plots of OPE - %s}' % (attr))
        plt.title(r"$\mathbf{Success \; plots \; of \; OPE \; on \; %s}$" % attr, fontsize=35)
    plt.axis([0, 1]+axis)
    success = {}
    thresholds = np.arange(0, 1.05, 0.05)
    for tracker_name in success_ret.keys():
        value = [v for k, v in success_ret[tracker_name].items() if k in videos]
        success[tracker_name] = np.mean(value)
    for idx, (tracker_name, auc) in  \
            enumerate(sorted(success.items(), key=lambda x:x[1], reverse=True)):
        if tracker_name == bold_name:
            #label = r"\textbf{[%.3f] %s}" % (auc, tracker_name)
            label  = r"$[%.3f] \; \mathbf{%s}$" % (auc, tracker_name)
        else:
            label = "[%.3f] " % (auc) + tracker_name

        c = COLOR[idx]

        linewidth = 2
        if tracker_name == "Ours":
            c = (1, 0, 0)
            LINE_STYLE[idx] = "-"
            linewidth = 3

        value = [v for k, v in success_ret[tracker_name].items() if k in videos]
        plt.plot(thresholds, np.mean(value, axis=0),
                color=c, linestyle=LINE_STYLE[idx], label=label, linewidth=linewidth)

    ax.legend(loc='lower left', labelspacing=0.2, fontsize=20)
    #ax.autoscale(enable=True, axis='both', tight=True)
    xmin, xmax, ymin, ymax = plt.axis()
    #ax.autoscale(enable=False)
    ymax += 0.03
    plt.axis([xmin, xmax, ymin, ymax])
    plt.xticks(np.arange(xmin, xmax+0.01, 0.1))
    plt.yticks(np.arange(ymin, ymax, 0.1))
    ax.set_aspect((xmax - xmin)/(ymax-ymin))
    plt.setp(ax.spines.values(), linewidth=2)

    #plt.savefig("/home/soonki/Pictures/suc.eps")
    plt.show()
    #plt.savefig("/home/soonki/Pictures/suc.png")

    if precision_ret:
        # norm precision plot
        fig, ax = plt.subplots(figsize=(10, 10))
        ax.grid(b=True)
        ax.set_aspect(50)
        plt.xlabel('Location error threshold', fontsize=25)
        plt.ylabel('Precision', fontsize=25)
        if attr == 'ALL':
            plt.title(r'\textbf{Precision plots of OPE on %s}' % (name))
        else:
            #plt.title(r'\textbf{Precision plots of OPE - %s}' % (attr))
            plt.title(r"$\mathbf{Precision \; plots \; of \; OPE \; on \; %s}$" % attr, fontsize=35)
        plt.axis([0, 50]+axis)
        precision = {}
        thresholds = np.arange(0, 51, 1)
        for tracker_name in precision_ret.keys():
            value = [v for k, v in precision_ret[tracker_name].items() if k in videos]
            precision[tracker_name] = np.mean(value, axis=0)[20]
        for idx, (tracker_name, pre) in \
                enumerate(sorted(precision.items(), key=lambda x:x[1], reverse=True)):
            if tracker_name == bold_name:
                # label = r"\textbf{[%.3f] %s}" % (auc, tracker_name)
                label = r"$[%.3f] \; \mathbf{%s}$" % (pre, tracker_name)
            else:
                label = "[%.3f] " % (pre) + tracker_name

            c = COLOR[idx]
            linewidth = 2
            if tracker_name == "Ours":
                c = (1, 0, 0)
                LINE_STYLE[idx] = "-"
                linewidth = 3

            value = [v for k, v in precision_ret[tracker_name].items() if k in videos]
            plt.plot(thresholds, np.mean(value, axis=0),
                    color=c, linestyle=LINE_STYLE[idx],label=label, linewidth=linewidth)

        ax.legend(loc='lower right', labelspacing=0.2, fontsize=20)
        ax.autoscale(enable=True, axis='both', tight=True)
        xmin, xmax, ymin, ymax = plt.axis()
        ax.autoscale(enable=False)
        ymax += 0.03
        plt.axis([xmin, xmax, ymin, ymax])
        plt.xticks(np.arange(xmin, xmax+0.01, 5))
        plt.yticks(np.arange(ymin, ymax, 0.1))
        ax.set_aspect((xmax - xmin)/(ymax-ymin))
        plt.setp(ax.spines.values(), linewidth=2)
        #plt.savefig("/home/soonki/Pictures/pre.eps", format='eps')
        plt.show()



    # norm precision plot
    if norm_precision_ret:
        fig, ax = plt.subplots(figsize=(10, 10))
        ax.grid(b=True)
        plt.xlabel('Location error threshold', fontsize=25)
        plt.ylabel('Precision', fontsize=25)
        if attr == 'ALL':
            plt.title(r'\textbf{Normalized Precision plots of OPE on %s}' % (name))
        else:
            plt.title(r"$\mathbf{Normalized \; Precision \; plots \; of \; OPE \; on \; %s}$" % attr, fontsize=25)
        norm_precision = {}
        thresholds = np.arange(0, 51, 1) / 100
        for tracker_name in precision_ret.keys():
            value = [v for k, v in norm_precision_ret[tracker_name].items() if k in videos]
            norm_precision[tracker_name] = np.mean(value, axis=0)[20]
        for idx, (tracker_name, pre) in \
                enumerate(sorted(norm_precision.items(), key=lambda x:x[1], reverse=True)):
            if tracker_name == bold_name:
                # label = r"\textbf{[%.3f] %s}" % (auc, tracker_name)
                label = r"$[%.3f] \; \mathbf{%s}$" % (pre, tracker_name)
            else:
                label = "[%.3f] " % (pre) + tracker_name
            value = [v for k, v in norm_precision_ret[tracker_name].items() if k in videos]

            c = COLOR[idx]
            linewidth = 2
            if tracker_name == "Ours":
                c = (1, 0, 0)
                LINE_STYLE[idx] = "-"
                linewidth = 3

            plt.plot(thresholds, np.mean(value, axis=0),
                    color=c, linestyle=LINE_STYLE[idx],label=label, linewidth=linewidth)

        ax.legend(loc='lower right', labelspacing=0.2, fontsize=20)
        ax.autoscale(enable=True, axis='both', tight=True)
        xmin, xmax, ymin, ymax = plt.axis()
        ax.autoscale(enable=False)
        ymax += 0.03
        plt.axis([xmin, xmax, ymin, ymax])
        plt.xticks(np.arange(xmin, xmax+0.01, 0.05))
        plt.yticks(np.arange(ymin, ymax, 0.1))
        ax.set_aspect((xmax - xmin)/(ymax-ymin))
        plt.setp(ax.spines.values(), linewidth=2)
        plt.savefig("/home/soonki/Pictures/norm_pre.eps", format='eps')
        plt.show()

