# Portions derived from RL-KSPs by Himeno Takahashi (2023-2025). Used with permission.
# (TODO: permission pending; see README "Provenance")
# coding: utf-8
import networkx as nx
import matplotlib.pyplot as plt
import math
import random
import re
import collections

class Graphs(nx.DiGraph):
    def __init__(self,commodity):
        self.G = nx.DiGraph() # 有向グラフを定義
        self.commodity = commodity #フローの品種数

        self.eps = 0 # 誤差の初期値
        self.delta = 0

        self.all_flows = list()

        super(Graphs, self).__init__() # nx.DiGraphkクラスを継承するために必要

    # def gridMaker(self, G, number_of_area, node, area_width, area_height, eps): # G,エリア数 1,ノード数,列数,行数,ε浮動小数点
    def gridMaker(self, G, node, area_width, area_height, eps, capa_l, capa_h): # G,エリア数 1,ノード数,列数,行数,ε浮動小数点
        self.G = G
        self.node = node # ノード数
        self.capa_l = capa_l
        self.capa_h = capa_h
        width = int(area_width) # 列数
        height = int(area_height) # 行数
        self.eps = eps # 初期値を設定
        self.delta=(1+self.eps)/(((1+self.eps)*self.node)**(1/self.eps))
        #グラフへノードを追加
        for i in range(1,self.node+1):
            self.G.add_node(i)
        #グラフへエッジの追加
        for w in range(1,width+1):
            for h in range(1,height+1):
                if(w==width and h==height):
                    break
                elif(w!=width and h==height):
                    self.G.add_bidirectionaledge(self.G,height*w,height*(w+1),capa_l,capa_h)
                elif(h!=height and w==width):
                    self.G.add_bidirectionaledge(self.G,(w-1)*height+h,(w-1)*height+(h+1),capa_l,capa_h)
                else:
                    self.G.add_bidirectionaledge(self.G,(w-1)*height+h,(w-1)*height+(h+1),capa_l,capa_h)
                    self.G.add_bidirectionaledge(self.G,(w-1)*height+h,w*height+h,capa_l,capa_h)

    # def randomGraph(self, G, n, k, seed, number_of_area, node, area_height):
    # def randomGraph(self, G, k, seed, node, capa_l, capa_h):
    def randomGraph(self, G, k, node, capa_l, capa_h):

        self.G = G
        self.node = node # node数
        self.capa_l = capa_l
        self.capa_h = capa_h
        ty = 0 # randomグラフにおいて、s=0だとnewman_watts_strogatz_graphになり、1だと任意のrandomグラフ
        if ty == 0:
            # 一旦NWSを作ってGに当てはめていく
            # NWS = nx.newman_watts_strogatz_graph(self.node, k, 0.5, seed=seed) # (node, Each node is joined with its k nearest neighbors in a ring topology, probability, seed)
            NWS = nx.newman_watts_strogatz_graph(self.node, k, 0.15) # (node, Each node is joined with its k nearest neighbors in a ring topology, probability, seed)

            for i in NWS.nodes():
                self.G.add_node(i)
            for (x, y) in NWS.edges():
                self.G.add_bidirectionaledge(self.G, x, y, self.capa_l,  self.capa_h) #下記の関数呼び出し

    def add_bidirectionaledge(self,G,x,y,capa_l,capa_h): # 双方向辺を追加する関数
        cap = random.randrange(capa_l,capa_h) # capacityの定義
        self.G.add_edge(x,y,capacity=int(cap)) # x --> y の辺を追加
        self.G.add_edge(y,x,capacity=int(cap)) # y --> x の辺を追加
    
    def nsfnet(self,G,capa_l,capa_h):
        self.G = G
        self.capa_l = capa_l
        self.capa_h = capa_h
        nodes = ["0", "1", "2", "3", "4", "5", "6", "7", "8", "9", "10", "11", "12", "13"]
        self.G.add_nodes_from(nodes)

        # エッジの追加（任意のトポロジ）
        edges = [
            ("0", "1"), ("0", "2"), ("0", "7"),
            ("1", "2"), ("1", "3"),
            ("2", "5"), 
            ("3", "4"), ("3", "10"), 
            ("4", "5"), ("4", "6"), 
            ("5", "9"), ("5", "12"), 
            ("6", "7"),
            ("7", "8"), 
            ("8", "9"), ("8", "11"), ("8", "13"),
            ("10", "11"), ("10", "13"),
            ("11", "12"),
            ("12", "13")
        ]
        self.G.add_edges_from(edges)

        for (x, y) in self.G.edges():
            self.G.add_bidirectionaledge(self.G, x, y, self.capa_l,  self.capa_h)

    def germany50(self,G,capa_l,capa_h):
        self.G = G
        self.capa_l = capa_l
        self.capa_h = capa_h
        # SNDlib germany50（https://sndlib.put.poznan.pl, native 形式）の NODES / LINKS
        # ノード番号は NODES の記載順。容量欄（既設容量 0）と DEMANDS は使わない
        #  0: Aachen
        #  1: Augsburg
        #  2: Bayreuth
        #  3: Berlin
        #  4: Bielefeld
        #  5: Braunschweig
        #  6: Bremen
        #  7: Bremerhaven
        #  8: Chemnitz
        #  9: Darmstadt
        # 10: Dortmund
        # 11: Dresden
        # 12: Duesseldorf
        # 13: Erfurt
        # 14: Essen
        # 15: Flensburg
        # 16: Frankfurt
        # 17: Freiburg
        # 18: Fulda
        # 19: Giessen
        # 20: Greifswald
        # 21: Hamburg
        # 22: Hannover
        # 23: Kaiserslautern
        # 24: Karlsruhe
        # 25: Kassel
        # 26: Kempten
        # 27: Kiel
        # 28: Koblenz
        # 29: Koeln
        # 30: Konstanz
        # 31: Leipzig
        # 32: Magdeburg
        # 33: Mannheim
        # 34: Muenchen
        # 35: Muenster
        # 36: Norden
        # 37: Nuernberg
        # 38: Oldenburg
        # 39: Osnabrueck
        # 40: Passau
        # 41: Regensburg
        # 42: Saarbruecken
        # 43: Schwerin
        # 44: Siegen
        # 45: Stuttgart
        # 46: Trier
        # 47: Ulm
        # 48: Wesel
        # 49: Wuerzburg
        nodes = [str(i) for i in range(50)]
        self.G.add_nodes_from(nodes)

        # 無向リンク 88 本（SNDlib のリンク ID 順）
        edges = [
            ("12", "14"), ("10", "14"), ("48", "14"), ("29", "12"), ("0", "29"), ("28", "29"),
            ("35", "10"), ("44", "10"), ("25", "10"), ("48", "0"), ("46", "0"), ("4", "35"),
            ("39", "35"), ("44", "28"), ("16", "28"), ("23", "28"), ("46", "28"), ("4", "44"),
            ("19", "44"), ("38", "48"), ("36", "48"), ("31", "3"), ("11", "3"), ("43", "3"),
            ("32", "3"), ("20", "3"), ("11", "31"), ("13", "31"), ("32", "31"), ("2", "31"),
            ("13", "11"), ("8", "11"), ("8", "13"), ("25", "13"), ("49", "13"), ("2", "8"),
            ("32", "43"), ("20", "43"), ("21", "43"), ("27", "43"), ("5", "32"), ("27", "21"),
            ("22", "21"), ("5", "21"), ("38", "6"), ("7", "6"), ("22", "6"), ("15", "27"),
            ("36", "38"), ("39", "38"), ("7", "15"), ("4", "22"), ("5", "22"), ("39", "22"),
            ("5", "4"), ("25", "5"), ("19", "25"), ("18", "25"), ("9", "16"), ("19", "16"),
            ("18", "16"), ("33", "9"), ("23", "9"), ("24", "33"), ("42", "23"), ("24", "23"),
            ("18", "19"), ("42", "46"), ("49", "18"), ("24", "42"), ("24", "45"), ("47", "45"),
            ("30", "45"), ("49", "45"), ("17", "24"), ("1", "47"), ("17", "30"), ("26", "30"),
            ("1", "34"), ("26", "34"), ("40", "34"), ("37", "34"), ("41", "34"), ("49", "1"),
            ("41", "40"), ("2", "37"), ("49", "37"), ("41", "37"),
        ]

        # リンクごとに容量を1回引き、両方向に同じ容量を設定する
        for (x, y) in edges:
            self.G.add_bidirectionaledge(self.G, x, y, self.capa_l,  self.capa_h)

    def ta2(self, G, capa_l, capa_h):
        """SNDlib ta2（65 ノード・無向リンク 108 本、#168）.

        https://sndlib.put.poznan.pl の native 形式の NODES / LINKS をそのまま写した。
        ノード番号は NODES の記載順（N1 → "0", ..., N65 → "64"）、リンクは SNDlib のリンク ID 順。
        germany50 と同じく、SNDlib の既設容量・モジュール容量と DEMANDS は使わず、
        リンクごとに [capa_l, capa_h) から容量を 1 回引いて両方向に同じ値を設定する。

        次数は 1〜10（次数 10 のハブが 2 つ、次数 1 の葉が 1 つ・橋 1 本）で、
        germany50（次数 2〜5）より偏りが大きい。直径 8。
        """
        self.G = G
        self.capa_l = capa_l
        self.capa_h = capa_h
        nodes = [str(i) for i in range(65)]
        self.G.add_nodes_from(nodes)

        # 無向リンク 108 本（SNDlib のリンク ID 順: L1_N1_N31, L2_N3_N30, ...）
        edges = [
            ("0", "30"), ("2", "29"), ("4", "50"), ("4", "24"), ("7", "34"), ("7", "44"),
            ("8", "29"), ("9", "29"), ("9", "41"), ("9", "1"), ("12", "22"), ("12", "61"),
            ("13", "21"), ("13", "0"), ("14", "58"), ("15", "6"), ("16", "18"), ("16", "5"),
            ("17", "63"), ("17", "43"), ("18", "44"), ("20", "57"), ("20", "8"), ("21", "40"),
            ("23", "50"), ("23", "47"), ("23", "25"), ("24", "60"), ("25", "14"), ("26", "48"),
            ("26", "16"), ("27", "31"), ("27", "29"), ("27", "28"), ("27", "30"), ("28", "29"),
            ("30", "31"), ("32", "8"), ("32", "9"), ("32", "37"), ("32", "29"), ("33", "54"),
            ("33", "63"), ("34", "11"), ("34", "10"), ("35", "49"), ("36", "53"), ("36", "45"),
            ("37", "24"), ("37", "19"), ("38", "30"), ("38", "1"), ("39", "6"), ("39", "49"),
            ("40", "22"), ("41", "44"), ("42", "0"), ("42", "12"), ("43", "55"), ("44", "34"),
            ("46", "41"), ("46", "44"), ("47", "60"), ("48", "3"), ("48", "25"), ("51", "2"),
            ("51", "29"), ("52", "27"), ("52", "21"), ("52", "35"), ("53", "1"), ("54", "51"),
            ("54", "55"), ("54", "50"), ("57", "29"), ("57", "19"), ("58", "44"), ("58", "3"),
            ("58", "56"), ("59", "56"), ("59", "11"), ("61", "15"), ("62", "24"), ("62", "26"),
            ("62", "32"), ("62", "5"), ("64", "45"), ("64", "42"), ("2", "27"), ("9", "27"),
            ("9", "46"), ("30", "13"), ("13", "40"), ("15", "12"), ("23", "14"), ("38", "27"),
            ("38", "45"), ("39", "12"), ("39", "15"), ("39", "29"), ("45", "27"), ("54", "23"),
            ("54", "27"), ("58", "34"), ("58", "59"), ("62", "29"), ("62", "58"), ("64", "12"),
        ]

        # リンクごとに容量を1回引き、両方向に同じ容量を設定する（germany50 と同じ）
        for (x, y) in edges:
            self.G.add_bidirectionaledge(self.G, x, y, self.capa_l, self.capa_h)
            